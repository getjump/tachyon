//! Fused decode kernels: one Metal dispatch per block instead of one per op.
//!
//! A decode step reads ~1.85 GB of weights, but the unfused path spent about
//! half of its GPU time on the fixed cost of ~3900 small dependent dispatches,
//! so each kernel here replaces a chain of MLX ops.
//! The contract is bit equality with that chain: the quantized dot products
//! reuse MLX's own `load_vector`/`qdot` helpers with MLX's lane layout, every
//! elementwise step keeps MLX's types and rounding points, and the library is
//! compiled with `MathMode::Safe` like MLX's precompiled kernels. The tests
//! below compare every kernel bit for bit with the op-by-op path.

use std::cell::OnceCell;

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_PREAMBLE, METAL_QUANTIZED, MathMode, MetalOutput, MlxArray};

use super::rows_ablate as ab;
use super::config::{NgramConfig, OutputGate};
use super::layers::{GatedDeltaNet, GatedResidual, Moe};
use super::moe::{RouterPrecision, TopKScoreDtype};
use super::weights::QuantLinear;

type R<T> = Result<T, Error>;

const KERNELS: &str = include_str!("fused.metal");
const LIBRARY: &str = "tachyon_qwen4_fused";

pub(crate) struct Fused {
    hyper_norm: FusedKernel,
    inject_norm: FusedKernel,
    mix_down: FusedKernel,
    mix_up: FusedKernel,
    mix_mid: FusedKernel,
    mix_post: FusedKernel,
    gdn_out_norm: FusedKernel,
    gdn_proj: FusedKernel,
    gdn_pre: FusedKernel,
    gdn_pre_rows: FusedKernel,
    gdn_decode: FusedKernel,
    moe_route: FusedKernel,
    moe_topk: FusedKernel,
    moe_gate_up: FusedKernel,
    moe_down: FusedKernel,
    moe_wsum: FusedKernel,
    moe_topk_rows: FusedKernel,
    moe_group: FusedKernel,
    moe_gate_up_grouped: FusedKernel,
    moe_down_grouped: FusedKernel,
    moe_combine: FusedKernel,
    ngram_index: FusedKernel,
    qmv_rows2: FusedKernel,
    gdn_proj2: FusedKernel,
    mix_down2: FusedKernel,
    mix_up2: FusedKernel,
    moe_route2: FusedKernel,
    moe_gate_up2: FusedKernel,
    moe_down2: FusedKernel,
    /// bf16 values of `1 / QK_HEAD_DIM` and `QK_HEAD_DIM ** -0.5`.
    qk_scales: (f32, f32),
}

/// Rows one threadgroup of `tachyon_mix_down` produces (`TQ_DOWN_ROWS`).
pub(crate) const DOWN_ROWS: usize = 4;

/// Output columns one simdgroup of `tachyon_mix_up` produces (`TQ_UP_COLS`).
pub(crate) const UP_COLS: usize = 2;

/// Router rows one simdgroup of `tachyon_moe_route` produces (`TQ_ROUTE_ROWS`).
pub(crate) const ROUTE_ROWS: usize = 2;

/// The router width and top-k `tachyon_moe_topk` is built for.
pub(crate) const MOE_EXPERTS: usize = 256;
pub(crate) const MOE_TOP_K: usize = 8;

/// Output columns one threadgroup of `tachyon_moe_down` produces (`TQ_MOE_COLS`).
pub(crate) const MOE_COLS: usize = 4;

/// Gate and up rows one simdgroup of `tachyon_moe_gate_up` produces
/// (`TQ_GATE_UP_ROWS`).
pub(crate) const GATE_UP_ROWS: usize = 2;

/// The key head width the q/k norm kernel is built for.
const QK_HEAD_DIM: usize = 128;

/// Simdgroups of one `tachyon_gdn_decode` threadgroup (`TQ_GDN_DECODE_SG`).
const GDN_DECODE_SIMDGROUPS: usize = 16;

/// The four input projections of one position, before any activation.
pub(crate) struct GdnProj {
    pub qkv: MlxArray,
    pub z: MlxArray,
    pub b: MlxArray,
    pub a: MlxArray,
}

/// One decode position of a GDN layer after its projections.
pub(crate) struct GdnStep {
    /// The gated out-norm, `[1, 1, value_dim]`: the input of `out_proj`.
    pub out: MlxArray,
    /// The next conv state, `[1, kernel - 1, conv_dim]`.
    pub conv: MlxArray,
    /// The next recurrent state, `[1, n_v, dv, dk]` f32.
    pub state: MlxArray,
}

/// What `tachyon_gdn_pre` produces from the projections.
pub(crate) struct GdnPre {
    pub q: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    /// The next conv state, `[1, kernel - 1, conv_dim]`.
    pub conv: MlxArray,
    pub beta: MlxArray,
    pub g: MlxArray,
}

pub(crate) fn bf16(shape: Vec<usize>) -> MetalOutput {
    MetalOutput {
        shape,
        dtype: DType::BF16,
    }
}

fn affine4(l: &QuantLinear) -> bool {
    l.bits == 4
        && l.group_size == 64
        && l.mode == "affine"
        && l.scales.dtype() == "bfloat16"
        && l.biases.as_ref().is_some_and(|b| b.dtype() == "bfloat16")
}

pub(crate) fn biases(l: &QuantLinear) -> R<&MlxArray> {
    l.biases
        .as_ref()
        .ok_or_else(|| Error::InvalidConfig("fused kernels need affine biases".into()))
}

/// Positions in a hyper-connection array `[.., hc * d]` of this mixer.
fn positions(m: &GatedResidual, hyper: &MlxArray) -> R<usize> {
    let width = m.hc * m.d;
    let size: usize = hyper.shape().iter().product();
    if size == 0 || size % width != 0 {
        return Err(Error::InvalidConfig(format!(
            "hyper-connection array of {size} values is not rows of {width}"
        )));
    }
    Ok(size / width)
}

/// Whether [`Fused::mix_pair`] covers this mixer.
pub(crate) fn mixer_pair_supported(m: &GatedResidual) -> bool {
    mixer_supported(m) && m.hc * m.d <= 16 * 512
}

/// Whether [`Fused::qmv_rows2`] reproduces `l.forward` row by row.
pub(crate) fn qmv_rows_supported(l: &QuantLinear) -> bool {
    affine4(l) && l.weight.shape().len() == 2 && (l.weight.shape()[1] * 8) % 512 == 0
}

/// Whether the fused kernels reproduce this mixer; other shapes keep the ops path.
pub(crate) fn mixer_supported(m: &GatedResidual) -> bool {
    let width = m.hc * m.d;
    let rows = m.lowrank + if m.combine { m.hc } else { 0 };
    m.hc == 4
        && m.d % 128 == 0
        && m.d <= 4096
        && width % 512 == 0
        && (4..=32).contains(&(width / 512))
        && m.lowrank == 256
        && m.lowrank % 64 == 0
        && m.lowrank % 512 != 0
        && m.norm.group == Some(m.d)
        && m.norm.weight.dtype() == "bfloat16"
        && m.norm.weight.shape() == [width]
        && affine4(&m.down)
        && affine4(&m.up)
        && m.down.weight.shape() == [rows, width / 8]
        && m.up.weight.shape() == [width, m.lowrank / 8]
}

fn affine4_rows(l: &QuantLinear, rows: usize, width: usize) -> bool {
    affine4(l) && l.weight.shape() == [rows, width / 8]
}

/// Whether the fused kernels reproduce this layer for one position.
pub(crate) fn gdn_supported(g: &GatedDeltaNet) -> bool {
    let Some(&packed) = g.in_proj_qkv.weight.shape().get(1) else {
        return false;
    };
    let hidden = packed * 8;
    g.dk == QK_HEAD_DIM
        && g.dv == g.dk
        && g.n_v % 4 == 0
        && g.key_dim == g.n_k * g.dk
        && g.value_dim == g.n_v * g.dv
        && g.conv_dim == 2 * g.key_dim + g.value_dim
        && (2..=8).contains(&g.conv_kernel)
        && hidden % 512 == 0
        && g.conv.dtype() == "bfloat16"
        && g.conv.shape() == [g.conv_dim, g.conv_kernel, 1]
        && g.dt_bias.dtype() == "bfloat16"
        && g.dt_bias.shape() == [g.n_v]
        && g.exp_a.dtype() == "float32"
        && g.exp_a.shape() == [g.n_v]
        && g.norm.weight.dtype() == "bfloat16"
        && g.norm.weight.shape() == [g.dv]
        && affine4_rows(&g.in_proj_qkv, g.conv_dim, hidden)
        && affine4_rows(&g.in_proj_z, g.value_dim, hidden)
        && affine4_rows(&g.in_proj_b, g.n_v, hidden)
        && affine4_rows(&g.in_proj_a, g.n_v, hidden)
}

/// Whether [`Fused::gdn_decode`] reproduces a layer that [`gdn_supported`]
/// accepts: the recurrence's key heads must divide its value heads.
pub(crate) fn gdn_decode_supported(g: &GatedDeltaNet) -> bool {
    g.dk == QK_HEAD_DIM && g.dv == g.dk && g.n_k > 0 && g.n_v % g.n_k == 0
}

/// Whether one-position GDN steps take [`Fused::gdn_decode`] instead of the
/// three-dispatch chain: opt-in with `TACHYON_GDN_DECODE_FUSED=1`. Same bits
/// either way. On an M4 Pro (20 GPU cores), with each layer's state cold in
/// DRAM, the single dispatch saved ~7.5 us of host time per layer but cost
/// 2-5 us of device time, likely because 32 head-sized threadgroups stream
/// the 4 MB of state slower than the packed kernel's 256; see
/// `gdn_decode_latency`. Never with MLX's own recurrence
/// (`TACHYON_GDN_CORE=1`), whose bits differ.
pub(crate) fn gdn_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_GDN_DECODE_FUSED").is_ok_and(|v| v == "1")
            && super::gdn::metal_recurrence()
    })
}

/// Launches a `tachyon_gdn_decode` build whose threadgroup holds `simdgroups`
/// simdgroups (its `TQ_GDN_DECODE_SG`).
fn gdn_decode_launch(
    kernel: &FusedKernel,
    simdgroups: usize,
    params: &[u8],
    g: &GatedDeltaNet,
    proj: &GdnProj,
    conv_state: &MlxArray,
    state: &MlxArray,
) -> R<GdnStep> {
    if !gdn_decode_supported(g) {
        return Err(Error::InvalidConfig(format!(
            "gdn_decode needs {QK_HEAD_DIM}-wide heads and n_v % n_k == 0, got dk {} dv {} n_k {} n_v {}",
            g.dk, g.dv, g.n_k, g.n_v
        )));
    }
    let threads = (32 * simdgroups) as u32;
    let mut out = kernel.launch(
        &[
            &proj.qkv,
            &proj.z,
            &proj.b,
            &proj.a,
            conv_state,
            &g.conv,
            &g.dt_bias,
            &g.exp_a,
            state,
            &g.norm.weight,
        ],
        &[
            bf16(vec![1, 1, g.value_dim]),
            bf16(vec![1, g.conv_kernel - 1, g.conv_dim]),
            MetalOutput {
                shape: vec![1, g.n_v, g.dv, g.dk],
                dtype: DType::F32,
            },
        ],
        params,
        [threads * g.n_v as u32, 1, 1],
        [threads, 1, 1],
    )?;
    let state = out.remove(2);
    let conv = out.remove(1);
    Ok(GdnStep {
        out: out.remove(0),
        conv,
        state,
    })
}

/// `tachyon_moe_route` built with `rows` router rows a simdgroup
/// (`TQ_ROUTE_ROWS`): the f32 router logits `[1, 1, experts]`.
fn moe_route_launch(kernel: &FusedKernel, rows: usize, m: &Moe, x: &MlxArray) -> R<MlxArray> {
    let experts = m.gate.shape()[0];
    Ok(kernel
        .launch(
            &[&m.gate, x],
            &[MetalOutput {
                shape: vec![1, 1, experts],
                dtype: DType::F32,
            }],
            &moe_params(m),
            [32 * (experts / rows) as u32, 1, 1],
            [32, 1, 1],
        )?
        .remove(0))
}

/// `tachyon_moe_gate_up` built with `rows` gate and up rows a simdgroup
/// (`TQ_GATE_UP_ROWS`): `(act, share)`, the activations of the routed and
/// shared experts `[1, top_k + 1, inner]` and the shared gate `[1]`.
fn moe_gate_up_launch(
    kernel: &FusedKernel,
    rows: usize,
    m: &Moe,
    w: RoutedWeights<'_>,
    x: &MlxArray,
    idx: &MlxArray,
) -> R<(MlxArray, MlxArray)> {
    let inner = m.switch.gate.hidden;
    let (gate, up) = (w.gate, w.up);
    let shared = &m.shared;
    let tiles = ((m.top_k + 1) * inner / (2 * rows) + 1) as u32;
    let mut mid = kernel.launch(
        &[
            &gate.weight,
            &gate.scales,
            biases(gate)?,
            &up.weight,
            &up.scales,
            biases(up)?,
            &shared.gate.weight,
            &shared.gate.scales,
            biases(&shared.gate)?,
            &shared.up.weight,
            &shared.up.scales,
            biases(&shared.up)?,
            &m.shared_gate.weight,
            &m.shared_gate.scales,
            biases(&m.shared_gate)?,
            idx,
            x,
        ],
        &[bf16(vec![1, m.top_k + 1, inner]), bf16(vec![1])],
        &moe_params(m),
        [32, 2 * tiles, 1],
        [32, 2, 1],
    )?;
    let share = mid.remove(1);
    Ok((mid.remove(0), share))
}

/// `tachyon_moe_down` built with `cols` output columns a threadgroup
/// (`TQ_MOE_COLS`): the down projections and the weighted combine.
fn moe_down_launch(
    kernel: &FusedKernel,
    cols: usize,
    m: &Moe,
    w: RoutedWeights<'_>,
    idx: &MlxArray,
    weight: &MlxArray,
    act: &MlxArray,
    share: &MlxArray,
) -> R<MlxArray> {
    let hidden = m.gate.shape()[1];
    let down = w.down;
    let shared = &m.shared;
    let slots = (m.top_k + 1) as u32;
    let mut out = kernel.launch(
        &[
            &down.weight,
            &down.scales,
            biases(down)?,
            &shared.down.weight,
            &shared.down.scales,
            biases(&shared.down)?,
            idx,
            weight,
            act,
            share,
        ],
        &[bf16(vec![1, 1, hidden])],
        &moe_params(m),
        [32, slots * (hidden / cols) as u32, 1],
        [32, slots, 1],
    )?;
    Ok(out.remove(0))
}

fn affine4_shape(l: &QuantLinear, shape: &[usize]) -> bool {
    affine4(l) && l.weight.shape() == shape
}

/// The routed gate/up/down matrices the expert kernels read: the block's own
/// `[experts, ...]` tensors, or an expert cache's slot arena with slot ids in
/// place of expert ids (the kernels address `idx * rows`, so a slot holding
/// an expert's bytes gives that expert's bits).
#[derive(Clone, Copy)]
pub(crate) struct RoutedWeights<'a> {
    pub gate: &'a QuantLinear,
    pub up: &'a QuantLinear,
    pub down: &'a QuantLinear,
}

impl<'a> RoutedWeights<'a> {
    pub(crate) fn of(m: &'a Moe) -> Self {
        Self {
            gate: &m.switch.gate.w,
            up: &m.switch.up.w,
            down: &m.switch.down.w,
        }
    }
}

/// Whether the fused kernels reproduce this block for one position.
pub(crate) fn moe_supported(m: &Moe) -> bool {
    moe_supported_with(m, MOE_EXPERTS)
}

/// [`moe_supported`] for a block whose routed experts live in an expert
/// cache: the switch holds `[0, ...]` placeholders with the per-expert shapes,
/// and the expert kernels read a slot arena of the same layout.
pub(crate) fn moe_cached_supported(m: &Moe) -> bool {
    m.switch.cache.is_some() && moe_supported_with(m, 0)
}

fn moe_supported_with(m: &Moe, routed: usize) -> bool {
    let &[experts, hidden] = m.gate.shape().as_slice() else {
        return false;
    };
    let inner = m.switch.gate.hidden;
    m.top_k == MOE_TOP_K
        && experts == MOE_EXPERTS
        && m.gate.dtype() == "bfloat16"
        && hidden % 512 == 0
        && inner % 512 == 0
        && hidden % MOE_COLS == 0
        && m.cfg.router_precision == RouterPrecision::F32
        && m.cfg.top_k_score_dtype == TopKScoreDtype::F32
        && affine4_shape(&m.switch.gate.w, &[routed, inner, hidden / 8])
        && affine4_shape(&m.switch.up.w, &[routed, inner, hidden / 8])
        && affine4_shape(&m.switch.down.w, &[routed, hidden, inner / 8])
        && affine4_rows(&m.shared.gate, inner, hidden)
        && affine4_rows(&m.shared.up, inner, hidden)
        && affine4_rows(&m.shared.down, hidden, inner)
        && affine4_rows(&m.shared_gate, 1, hidden)
}

/// Heads of one n-gram table the index kernel holds; `TQ_NGRAM_HEADS`.
const NGRAM_HEADS: usize = 16;

/// Whether `tachyon_ngram_index` reproduces `NGramEmbedding`'s hashing.
pub(crate) fn ngram_supported(cfg: &NgramConfig) -> bool {
    let fits = |v: &usize| i32::try_from(*v).is_ok();
    cfg.size >= 2
        && cfg.heads <= NGRAM_HEADS
        && cfg.heads == (cfg.size - 1) * cfg.heads_per_ngram
        && cfg.multipliers.len() >= cfg.size
        && cfg.vocab_sizes.len() == cfg.heads
        && cfg.offsets.len() == cfg.heads
        && cfg.vocab_sizes.iter().all(|v| *v > 0 && fits(v))
        && cfg.offsets.iter().all(fits)
        && i32::try_from(cfg.eos).is_ok()
}

pub(crate) fn pack(words: &[[u8; 4]]) -> Vec<u8> {
    words.iter().flatten().copied().collect()
}

/// The bf16 value a `*_scalar` op gives `value`, as the op itself rounds it.
fn bf16_scalar(value: f32) -> R<f32> {
    let one = MlxArray::from_f32(&[1], &[1.0])?.astype(DType::BF16)?;
    let rounded = one.multiply_scalar(value)?.astype(DType::F32)?;
    Ok(rounded.to_vec_f32()?[0])
}

pub(crate) fn mix_params(m: &GatedResidual, rows: usize) -> [u8; 20] {
    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&(m.d as i32).to_le_bytes());
    out[4..8].copy_from_slice(&(m.hc as i32).to_le_bytes());
    out[8..12].copy_from_slice(&(m.lowrank as i32).to_le_bytes());
    out[12..16].copy_from_slice(&(rows as i32).to_le_bytes());
    out[16..20].copy_from_slice(&m.norm.eps.to_le_bytes());
    out
}

fn moe_params(m: &Moe) -> Vec<u8> {
    let int = |v: usize| (v as i32).to_le_bytes();
    pack(&[
        int(m.gate.shape()[1]),
        int(m.switch.gate.hidden),
        int(m.gate.shape()[0]),
        int(m.top_k),
    ])
}

impl Fused {
    fn new() -> R<Self> {
        let source = format!("{METAL_PREAMBLE}\n{METAL_QUANTIZED}\n{KERNELS}");
        let kernel = |name: &str| tachyon_mlx::fused_kernel(LIBRARY, &source, name, MathMode::Safe);
        Ok(Self {
            hyper_norm: kernel("tachyon_hyper_norm")?,
            inject_norm: kernel("tachyon_inject_norm")?,
            mix_down: kernel("tachyon_mix_down")?,
            mix_up: kernel("tachyon_mix_up")?,
            mix_mid: kernel("tachyon_mix_mid")?,
            mix_post: kernel("tachyon_mix_post")?,
            gdn_out_norm: kernel("tachyon_gdn_out_norm")?,
            gdn_proj: kernel("tachyon_gdn_proj")?,
            gdn_pre: kernel("tachyon_gdn_pre")?,
            gdn_pre_rows: kernel("tachyon_gdn_pre_rows")?,
            gdn_decode: kernel("tachyon_gdn_decode")?,
            moe_route: kernel("tachyon_moe_route")?,
            moe_topk: kernel("tachyon_moe_topk")?,
            moe_gate_up: kernel("tachyon_moe_gate_up")?,
            moe_down: kernel("tachyon_moe_down")?,
            moe_wsum: kernel("tachyon_moe_wsum")?,
            moe_topk_rows: kernel("tachyon_moe_topk_rows")?,
            moe_group: kernel("tachyon_moe_group")?,
            moe_gate_up_grouped: kernel("tachyon_moe_gate_up_grouped")?,
            moe_down_grouped: kernel("tachyon_moe_down_grouped")?,
            moe_combine: kernel("tachyon_moe_combine")?,
            ngram_index: kernel("tachyon_ngram_index")?,
            qmv_rows2: kernel("tachyon_qmv_rows2")?,
            gdn_proj2: kernel("tachyon_gdn_proj2")?,
            mix_down2: kernel("tachyon_mix_down2")?,
            mix_up2: kernel("tachyon_mix_up2")?,
            moe_route2: kernel("tachyon_moe_route2")?,
            moe_gate_up2: kernel("tachyon_moe_gate_up2")?,
            moe_down2: kernel("tachyon_moe_down2")?,
            qk_scales: {
                let inv = (QK_HEAD_DIM as f64).powf(-0.5);
                (bf16_scalar((inv * inv) as f32)?, bf16_scalar(inv as f32)?)
            },
        })
    }

    pub(crate) fn gdn_params(&self, g: &GatedDeltaNet) -> Vec<u8> {
        let inv = (g.dk as f64).powf(-0.5);
        let qk_eps = (1e-6_f64 * inv * inv) as f32;
        let int = |v: usize| (v as i32).to_le_bytes();
        pack(&[
            int(g.in_proj_qkv.weight.shape()[1] * 8),
            int(g.conv_dim),
            int(g.value_dim),
            int(g.n_v),
            int(2 * g.key_dim),
            int(g.conv_kernel),
            int(g.dk),
            int(g.n_k),
            int(matches!(g.norm.gate, OutputGate::Silu) as usize),
            g.norm.eps.to_le_bytes(),
            qk_eps.to_le_bytes(),
            self.qk_scales.0.to_le_bytes(),
            self.qk_scales.1.to_le_bytes(),
        ])
    }

    /// The four input projections as one dispatch.
    pub fn gdn_proj(&self, g: &GatedDeltaNet, x: &MlxArray) -> R<GdnProj> {
        self.gdn_proj_rows(g, x, 1)
    }

    /// [`Self::gdn_proj`] for one or two positions, `x` `[1, positions,
    /// hidden]`; two positions read the weights once and keep the one-row bits.
    pub fn gdn_proj_rows(&self, g: &GatedDeltaNet, x: &MlxArray, positions: usize) -> R<GdnProj> {
        let rows = g.conv_dim + g.value_dim + 2 * g.n_v;
        let tiles = rows.div_ceil(8) as u32;
        let (qkv, z, b, a) = (&g.in_proj_qkv, &g.in_proj_z, &g.in_proj_b, &g.in_proj_a);
        let kernel = match positions {
            1 => &self.gdn_proj,
            2 => &self.gdn_proj2,
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "gdn_proj covers one or two positions, not {positions}"
                )));
            }
        };
        let mut out = kernel.launch(
            &[
                &qkv.weight,
                &qkv.scales,
                biases(qkv)?,
                &z.weight,
                &z.scales,
                biases(z)?,
                &b.weight,
                &b.scales,
                biases(b)?,
                &a.weight,
                &a.scales,
                biases(a)?,
                x,
            ],
            &[
                bf16(vec![1, positions, g.conv_dim]),
                bf16(vec![1, positions, g.n_v, g.dv]),
                bf16(vec![1, positions, g.n_v]),
                bf16(vec![1, positions, g.n_v]),
            ],
            &self.gdn_params(g),
            [32, 2 * tiles, 1],
            [32, 2, 1],
        )?;
        let a = out.remove(3);
        let b = out.remove(2);
        let z = out.remove(1);
        Ok(GdnProj {
            qkv: out.remove(0),
            z,
            b,
            a,
        })
    }

    /// The causal conv with its activation and next state, the q/k norm,
    /// `beta` and `g`: everything between the projections and the recurrence.
    pub fn gdn_pre(&self, g: &GatedDeltaNet, proj: &GdnProj, conv_state: &MlxArray) -> R<GdnPre> {
        self.gdn_pre_rows(g, &proj.qkv, &proj.b, &proj.a, conv_state, 1, 1)
    }

    /// [`Self::gdn_pre`] for `positions` new tokens, `qkv` `[1, positions,
    /// conv_dim]` and `b`, `a` `[1, positions, n_v]` from the projections.
    /// One position keeps the decode kernel, which spends nothing on rows.
    pub fn gdn_pre_rows(
        &self,
        g: &GatedDeltaNet,
        qkv: &MlxArray,
        b: &MlxArray,
        a: &MlxArray,
        conv_state: &MlxArray,
        batch: usize,
        positions: usize,
    ) -> R<GdnPre> {
        let groups = (g.conv_dim / g.dk + g.n_v.div_ceil(32)) as u32;
        let pre = if positions == 1 && batch == 1 {
            &self.gdn_pre
        } else {
            &self.gdn_pre_rows
        };
        let mut out = pre.launch(
            &[qkv, b, a, conv_state, &g.conv, &g.dt_bias, &g.exp_a],
            &[
                bf16(vec![batch, positions, g.n_k, g.dk]),
                bf16(vec![batch, positions, g.n_k, g.dk]),
                bf16(vec![batch, positions, g.n_v, g.dv]),
                bf16(vec![batch, g.conv_kernel - 1, g.conv_dim]),
                bf16(vec![batch, positions, g.n_v]),
                MetalOutput {
                    shape: vec![batch, positions, g.n_v],
                    dtype: DType::F32,
                },
            ],
            &self.gdn_params(g),
            [32 * groups, positions as u32, batch as u32],
            [32, 1, 1],
        )?;
        let g_out = out.remove(5);
        let beta = out.remove(4);
        let conv = out.remove(3);
        let v = out.remove(2);
        let k = out.remove(1);
        Ok(GdnPre {
            q: out.remove(0),
            k,
            v,
            conv,
            beta,
            g: g_out,
        })
    }

    /// [`Self::gdn_pre`], the recurrence and [`Self::gdn_out`] for one
    /// position as one dispatch, with their bits. `state` is the f32
    /// recurrent state `[1, n_v, dv, dk]`; needs [`gdn_decode_supported`].
    pub fn gdn_decode(
        &self,
        g: &GatedDeltaNet,
        proj: &GdnProj,
        conv_state: &MlxArray,
        state: &MlxArray,
    ) -> R<GdnStep> {
        gdn_decode_launch(
            &self.gdn_decode,
            GDN_DECODE_SIMDGROUPS,
            &self.gdn_params(g),
            g,
            proj,
            conv_state,
            state,
        )
    }

    /// `RmsNormGated::forward(y, z)` flattened to `[1, positions, value_dim]`.
    pub fn gdn_out(&self, g: &GatedDeltaNet, y: &MlxArray, z: &MlxArray) -> R<MlxArray> {
        let threads = (g.dv / 4) as u32;
        let size: usize = y.shape().iter().product();
        if size == 0 || size % g.value_dim != 0 {
            return Err(Error::InvalidConfig(format!(
                "GDN output of {size} values is not rows of {}",
                g.value_dim
            )));
        }
        let positions = size / g.value_dim;
        let mut out = self.gdn_out_norm.launch(
            &[y, z, &g.norm.weight],
            &[bf16(vec![1, positions, g.value_dim])],
            &self.gdn_params(g),
            [threads * (g.n_v * positions) as u32, 1, 1],
            [threads, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// `m.norm.forward(hyper)` for one `[1, 1, hc * d]` position.
    pub fn norm(&self, m: &GatedResidual, hyper: &MlxArray) -> R<MlxArray> {
        if ab::on(ab::NORMS) {
            return hyper.try_clone();
        }
        let threads = (m.d / 4) as u32;
        let positions = positions(m, hyper)?;
        let mut out = self.hyper_norm.launch(
            &[hyper, &m.norm.weight],
            &[bf16(vec![1, positions, m.hc * m.d])],
            &mix_params(m, 0),
            [threads * (m.hc * positions) as u32, 1, 1],
            [threads, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// `inject_hyper(hyper, x, inject)` and the norm of its result:
    /// `(hyper + x * inject, normed)`.
    pub fn inject_norm(
        &self,
        m: &GatedResidual,
        hyper: &MlxArray,
        x: &MlxArray,
        inject: &MlxArray,
    ) -> R<(MlxArray, MlxArray)> {
        if ab::on(ab::NORMS) {
            // Probe stand-in: `(hyper, hyper)`; `x` and `inject` stay in the graph.
            return Ok((ab::keep(hyper, &[x, inject])?, hyper.try_clone()?));
        }
        let threads = (m.d / 4) as u32;
        let width = m.hc * m.d;
        let positions = positions(m, hyper)?;
        let mut out = self.inject_norm.launch(
            &[hyper, x, inject, &m.norm.weight],
            &[
                bf16(vec![1, positions, width]),
                bf16(vec![1, positions, width]),
            ],
            &mix_params(m, 0),
            [threads * (m.hc * positions) as u32, 1, 1],
            [threads, 1, 1],
        )?;
        let normed = out.remove(1);
        Ok((out.remove(0), normed))
    }

    /// The down projection with its gates: `(low, inject)`. `inject` is
    /// meaningful only for a combining mixer.
    pub fn mix_down(&self, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let rows = m.down.weight.shape()[0];
        let threads = (m.hc * m.d / 16) as u32;
        let mut down = self.mix_down.launch(
            &[&m.down.weight, &m.down.scales, biases(&m.down)?, normed],
            &[bf16(vec![1, 1, m.lowrank]), bf16(vec![1, 1, m.hc])],
            &mix_params(m, rows),
            [threads, rows.div_ceil(DOWN_ROWS) as u32, 1],
            [threads, 1, 1],
        )?;
        let inject = down.remove(1);
        Ok((down.remove(0), inject))
    }

    /// The up projection, its gate and the mean over the streams.
    pub fn mix_up(&self, m: &GatedResidual, low: &MlxArray, normed: &MlxArray) -> R<MlxArray> {
        let rows = m.down.weight.shape()[0];
        let mut up = self.mix_up.launch(
            &[&m.up.weight, &m.up.scales, biases(&m.up)?, low, normed],
            &[bf16(vec![1, 1, m.d])],
            &mix_params(m, rows),
            [32, 2 * m.d.div_ceil(2 * UP_COLS) as u32, 1],
            [32, 2, 1],
        )?;
        Ok(up.remove(0))
    }

    /// Merged-table rows, `[1, 1, heads]`, of the n-grams that end in `token`:
    /// a one-element u32 array that may still be on the device. `history` is
    /// the `size - 1` tokens before it.
    pub fn ngram_index(&self, cfg: &NgramConfig, token: &MlxArray, history: &[u32]) -> R<MlxArray> {
        let prev = cfg.size - 1;
        if history.len() != prev {
            return Err(Error::InvalidConfig(format!(
                "n-gram history holds {} tokens, needs {prev}",
                history.len()
            )));
        }
        let eos = cfg.eos;
        let mut hashes = [0i64; NGRAM_HEADS];
        let mut sizes = [1i64; NGRAM_HEADS];
        let mut offsets = [0i32; NGRAM_HEADS];
        let mut eos_index = [0i32; NGRAM_HEADS];
        let mut seen = 0i64;
        let mut all_eos = i64::from(eos).wrapping_mul(cfg.multipliers[0]);
        let mut prev_eos = false;
        for step in 1..cfg.size {
            let older = if prev_eos { eos } else { history[prev - step] };
            prev_eos = older == eos;
            seen ^= i64::from(older).wrapping_mul(cfg.multipliers[step]);
            all_eos ^= i64::from(eos).wrapping_mul(cfg.multipliers[step]);
            for h in 0..cfg.heads_per_ngram {
                let head = (step - 1) * cfg.heads_per_ngram + h;
                let size = cfg.vocab_sizes[head] as i64;
                hashes[head] = seen;
                sizes[head] = size;
                offsets[head] = cfg.offsets[head] as i32;
                eos_index[head] = cfg.offsets[head] as i32 + (all_eos % size) as i32;
            }
        }
        let mut params = Vec::with_capacity(400);
        params.extend_from_slice(&cfg.multipliers[0].to_le_bytes());
        params.extend(hashes.iter().flat_map(|v| v.to_le_bytes()));
        params.extend(sizes.iter().flat_map(|v| v.to_le_bytes()));
        params.extend(offsets.iter().flat_map(|v| v.to_le_bytes()));
        params.extend(eos_index.iter().flat_map(|v| v.to_le_bytes()));
        params.extend_from_slice(&(eos as i32).to_le_bytes());
        params.extend_from_slice(&(cfg.heads as i32).to_le_bytes());
        let heads = cfg.heads as u32;
        let mut out = self.ngram_index.launch(
            &[token],
            &[MetalOutput {
                shape: vec![1, 1, cfg.heads],
                dtype: DType::I32,
            }],
            &params,
            [heads, 1, 1],
            [heads, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// The router: top-k expert ids and their softmax weights, `[1, 1, top_k]`.
    pub fn moe_route(&self, m: &Moe, x: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let logits = moe_route_launch(&self.moe_route, ROUTE_ROWS, m, x)?;
        self.moe_topk_one(m, &logits)
    }

    fn moe_topk_one(&self, m: &Moe, logits: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let mut picked = self.moe_topk.launch(
            &[logits],
            &[
                MetalOutput {
                    shape: vec![1, 1, m.top_k],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![1, 1, m.top_k],
                    dtype: DType::F32,
                },
            ],
            &[],
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        let weight = picked.remove(1);
        Ok((picked.remove(0), weight))
    }

    /// The routed and shared experts for the picked ids: `Moe::forward`'s output.
    pub fn moe_experts(
        &self,
        m: &Moe,
        x: &MlxArray,
        idx: &MlxArray,
        weight: &MlxArray,
    ) -> R<MlxArray> {
        self.moe_experts_with(m, RoutedWeights::of(m), x, idx, weight)
    }

    /// [`Self::moe_experts`] over explicit routed matrices: `idx` indexes
    /// their leading axis (expert ids for the block's own tensors, slots for
    /// an expert cache's arena).
    pub(crate) fn moe_experts_with(
        &self,
        m: &Moe,
        w: RoutedWeights<'_>,
        x: &MlxArray,
        idx: &MlxArray,
        weight: &MlxArray,
    ) -> R<MlxArray> {
        let (act, share) = moe_gate_up_launch(&self.moe_gate_up, GATE_UP_ROWS, m, w, x, idx)?;
        moe_down_launch(&self.moe_down, MOE_COLS, m, w, idx, weight, &act, &share)
    }

    /// `Moe::forward(x, 1, 1)` for one `[1, 1, hidden]` position.
    pub fn moe(&self, m: &Moe, x: &MlxArray) -> R<MlxArray> {
        let (idx, weight) = self.moe_route(m, x)?;
        self.moe_experts(m, x, &idx, &weight)
    }

    /// [`Self::moe`] for a `[1, 2, hidden]` pair of positions, each row with
    /// the one-position bits.
    /// An expert picked by both rows and the shared expert are read once.
    pub fn moe_pair(&self, m: &Moe, x: &MlxArray) -> R<MlxArray> {
        let (idx, weight) = self.moe_route_pair(m, x)?;
        if std::env::var_os("TQ_OVERLAP").is_some() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SHARED: AtomicU64 = AtomicU64::new(0);
            static CALLS: AtomicU64 = AtomicU64::new(0);
            let ids: Vec<u32> = idx
                .astype(DType::I32)?
                .to_vec_i32()?
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let (a, b) = ids.split_at(m.top_k);
            let common = a.iter().filter(|e| b.contains(e)).count() as u64;
            let shared = SHARED.fetch_add(common, Ordering::Relaxed) + common;
            let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            if calls % 400 == 0 {
                eprintln!(
                    "OVERLAP calls={calls} common_per_layer={:.3}",
                    shared as f64 / calls as f64
                );
            }
        }
        self.moe_experts_pair(m, x, &idx, &weight)
    }

    /// [`Self::moe_route`] for a `[1, 2, hidden]` pair: `[2, top_k]` ids and
    /// weights.
    pub fn moe_route_pair(&self, m: &Moe, x: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let experts = m.gate.shape()[0];
        let params = moe_params(m);
        let logits = self
            .moe_route2
            .launch(
                &[&m.gate, x],
                &[MetalOutput {
                    shape: vec![2, experts],
                    dtype: DType::F32,
                }],
                &params,
                [32 * (experts / ROUTE_ROWS) as u32, 1, 1],
                [32, 1, 1],
            )?
            .remove(0);
        let mut picked = self.moe_topk_rows.launch(
            &[&logits],
            &[
                MetalOutput {
                    shape: vec![2, m.top_k],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![2, m.top_k],
                    dtype: DType::F32,
                },
            ],
            &[],
            [2048, 1, 1],
            [1024, 1, 1],
        )?;
        let weight = picked.remove(1);
        Ok((picked.remove(0), weight))
    }

    /// [`Self::moe_experts`] for a `[1, 2, hidden]` pair and its picks.
    pub fn moe_experts_pair(
        &self,
        m: &Moe,
        x: &MlxArray,
        idx: &MlxArray,
        weight: &MlxArray,
    ) -> R<MlxArray> {
        let hidden = m.gate.shape()[1];
        let inner = m.switch.gate.hidden;
        let params = moe_params(m);
        let (gate, up, down) = (&m.switch.gate.w, &m.switch.up.w, &m.switch.down.w);
        let shared = &m.shared;
        let tiles = ((2 * m.top_k + 1) * inner / 4 + 1) as u32;
        let mut mid = self.moe_gate_up2.launch(
            &[
                &gate.weight,
                &gate.scales,
                biases(gate)?,
                &up.weight,
                &up.scales,
                biases(up)?,
                &shared.gate.weight,
                &shared.gate.scales,
                biases(&shared.gate)?,
                &shared.up.weight,
                &shared.up.scales,
                biases(&shared.up)?,
                &m.shared_gate.weight,
                &m.shared_gate.scales,
                biases(&m.shared_gate)?,
                idx,
                x,
            ],
            &[bf16(vec![2, m.top_k + 1, inner]), bf16(vec![2])],
            &params,
            [32, 2 * tiles, 1],
            [32, 2, 1],
        )?;
        let share = mid.remove(1);
        let act = mid.remove(0);
        if std::env::var_os("TQ_DOWN_SPLIT").is_some() {
            let k = m.top_k as i32;
            let (kk, inn) = (k + 1, inner as i32);
            let mut rows = Vec::with_capacity(2);
            for r in 0..2i32 {
                let a = act.slice(&[r, 0, 0], &[r + 1, kk, inn], &[1, 1, 1])?;
                let i = idx.slice(&[r, 0], &[r + 1, k], &[1, 1])?;
                let w = weight.slice(&[r, 0], &[r + 1, k], &[1, 1])?;
                let s = share.slice(&[r], &[r + 1], &[1])?;
                rows.push(moe_down_launch(
                    &self.moe_down,
                    MOE_COLS,
                    m,
                    RoutedWeights::of(m),
                    &i,
                    &w,
                    &a,
                    &s,
                )?);
            }
            return tachyon_mlx::concatenate(&[&rows[0], &rows[1]], 1);
        }
        let slots = (m.top_k + 1) as u32;
        let mut out = self.moe_down2.launch(
            &[
                &down.weight,
                &down.scales,
                biases(down)?,
                &shared.down.weight,
                &shared.down.scales,
                biases(&shared.down)?,
                idx,
                weight,
                &act,
                &share,
            ],
            &[bf16(vec![1, 2, hidden])],
            &params,
            [32, slots * (hidden / MOE_COLS) as u32, 2],
            [32, slots, 1],
        )?;
        Ok(out.remove(0))
    }

    /// The tail of `Moe::forward` for sorted routed rows, `[1, positions, d]`:
    /// rows put back in top-k order, weighted by the f32 scores, summed over
    /// top-k, rounded to bf16 and added to the gated shared expert.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_wsum(
        &self,
        down: &MlxArray,
        inverse: &MlxArray,
        weight: &MlxArray,
        share: &MlxArray,
        shared: &MlxArray,
        positions: usize,
        d: usize,
        top_k: usize,
    ) -> R<MlxArray> {
        let int = |v: usize| (v as i32).to_le_bytes();
        let mut out = self.moe_wsum.launch(
            &[down, inverse, weight, share, shared],
            &[bf16(vec![1, positions, d])],
            &pack(&[int(top_k), int(d), int(positions)]),
            [d as u32, positions as u32, 1],
            [256.min(d) as u32, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// `Moe::forward` for several positions whose routed rows MLX would
    /// multiply with `gather_qmv` (one expert matrix-vector product per row):
    /// the same per-row arithmetic as decode. `logits` is MLX's f32 router
    /// matmul and `share`/`shared` MLX's shared expert, since those run as
    /// matrix products for several positions.
    pub fn moe_rows(
        &self,
        m: &Moe,
        x: &MlxArray,
        logits: &MlxArray,
        share: &MlxArray,
        shared: &MlxArray,
    ) -> R<MlxArray> {
        let hidden = m.gate.shape()[1];
        let positions = x.shape().iter().product::<usize>() / hidden;
        let (idx, weight) = self.moe_topk_many(m, logits, positions)?;
        self.moe_grouped(m, x, &idx, &weight, share, shared, positions)
    }

    /// The top-k ids and softmax weights of `positions` rows of f32 router
    /// logits `[positions, experts]`: `[positions, top_k]` each.
    pub(crate) fn moe_topk_many(
        &self,
        m: &Moe,
        logits: &MlxArray,
        positions: usize,
    ) -> R<(MlxArray, MlxArray)> {
        let mut picked = self.moe_topk_rows.launch(
            &[logits],
            &[
                MetalOutput {
                    shape: vec![positions, m.top_k],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![positions, m.top_k],
                    dtype: DType::F32,
                },
            ],
            &[],
            [1024 * positions as u32, 1, 1],
            [1024, 1, 1],
        )?;
        let weight = picked.remove(1);
        let idx = picked.remove(0);
        Ok((idx, weight))
    }

    /// The routed experts of [`Self::moe_rows`] one expert at a time: rows are
    /// grouped by expert and each expert matrix is read once for all its rows
    /// (MLX reads it once per row), then the weighted sum runs in top-k order.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped(
        &self,
        m: &Moe,
        x: &MlxArray,
        idx: &MlxArray,
        weight: &MlxArray,
        share: &MlxArray,
        shared: &MlxArray,
        positions: usize,
    ) -> R<MlxArray> {
        let hidden = m.gate.shape()[1];
        let inner = m.switch.gate.hidden;
        let experts = m.gate.shape()[0];
        let rows = positions * m.top_k;
        let params = moe_params(m);
        let mut grouped = self.moe_group.launch(
            &[idx],
            &[
                MetalOutput {
                    shape: vec![experts + 1],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![rows],
                    dtype: DType::U32,
                },
            ],
            &(rows as i32).to_le_bytes(),
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        let members = grouped.remove(1);
        let offsets = grouped.remove(0);
        let (gate, up, down) = (&m.switch.gate.w, &m.switch.up.w, &m.switch.down.w);
        let x = x.contiguous()?;
        let act = self
            .moe_gate_up_grouped
            .launch(
                &[
                    &gate.weight,
                    &gate.scales,
                    biases(gate)?,
                    &up.weight,
                    &up.scales,
                    biases(up)?,
                    &offsets,
                    &members,
                    &x,
                ],
                &[bf16(vec![rows, inner])],
                &params,
                [32 * (inner / 4) as u32, 2 * experts as u32, 1],
                [32, 2, 1],
            )?
            .remove(0);
        let routed = self
            .moe_down_grouped
            .launch(
                &[
                    &down.weight,
                    &down.scales,
                    biases(down)?,
                    &offsets,
                    &members,
                    &act,
                ],
                &[bf16(vec![rows, hidden])],
                &params,
                [32 * (hidden / (2 * MOE_COLS)) as u32, 2 * experts as u32, 1],
                [32, 2, 1],
            )?
            .remove(0);
        let int = |v: usize| (v as i32).to_le_bytes();
        let share = share.contiguous()?;
        let shared = shared.contiguous()?;
        let mut out = self.moe_combine.launch(
            &[&routed, weight, &share, &shared],
            &[bf16(vec![1, positions, hidden])],
            &pack(&[int(m.top_k), int(hidden), int(positions)]),
            [hidden as u32, positions as u32, 1],
            [256.min(hidden) as u32, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// `l.forward(x)` for two positions, `x` `[1, 2, in]`: each row has the
    /// bits of MLX's one-row `qmv_fast`, and the weights are read once for
    /// both rows.
    pub fn qmv_rows2(&self, l: &QuantLinear, x: &MlxArray) -> R<MlxArray> {
        let n = l.weight.shape()[0];
        let k = l.weight.shape()[1] * 8;
        let int = |v: usize| (v as i32).to_le_bytes();
        let mut out = self.qmv_rows2.launch(
            &[&l.weight, &l.scales, biases(l)?, x],
            &[bf16(vec![1, 2, n])],
            &pack(&[int(k), int(n)]),
            [32, 2 * n.div_ceil(8) as u32, 1],
            [32, 2, 1],
        )?;
        Ok(out.remove(0))
    }

    /// The rest of `GatedResidual::forward` after the norm: `(mixed, inject)`.
    pub fn mix(&self, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let (low, inject) = self.mix_down(m, normed)?;
        Ok((self.mix_up(m, &low, normed)?, inject))
    }

    /// [`Self::mix`] for two positions, `normed` `[1, 2, hc * d]`: each row
    /// has the one-position bits and the weights are read once.
    pub fn mix_pair(&self, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let rows = m.down.weight.shape()[0];
        let threads = (m.hc * m.d / 16) as u32;
        let mut down = self.mix_down2.launch(
            &[&m.down.weight, &m.down.scales, biases(&m.down)?, normed],
            &[bf16(vec![1, 2, m.lowrank]), bf16(vec![1, 2, m.hc])],
            &mix_params(m, rows),
            [threads, rows.div_ceil(DOWN_ROWS) as u32, 1],
            [threads, 1, 1],
        )?;
        let inject = down.remove(1);
        let low = down.remove(0);
        let mut up = self.mix_up2.launch(
            &[&m.up.weight, &m.up.scales, biases(&m.up)?, &low, normed],
            &[bf16(vec![1, 2, m.d])],
            &mix_params(m, rows),
            [32, 2 * m.d.div_ceil(2 * UP_COLS) as u32, 1],
            [32, 2, 1],
        )?;
        Ok((up.remove(0), inject))
    }

    /// [`Self::mix`] for any number of positions: the projections stay MLX's
    /// own quantized matmuls, their gates and the mean over the streams are
    /// one kernel each. `inject` is meaningful only for a combining mixer.
    pub fn mix_rows(&self, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let positions = positions(m, normed)?;
        let down = m.down.forward(normed)?;
        if ab::on(ab::MIX_GLUE) {
            // Probe stand-in for `mix_mid` and `mix_post`: constants for the
            // low-rank activations, the injection and the mixed input; both
            // qmm run.
            let mid = ab::keep(
                &ab::konst(&[1, positions, m.lowrank], DType::BF16, None)?,
                &[&down],
            )?;
            let inject = ab::konst(&[1, positions, m.hc], DType::BF16, None)?;
            let up = m.up.forward(&mid)?;
            // A strided slice of `normed` as the mixed input costs a copy in
            // every consumer (measured +4 ms); a per-token random constant has
            // no cost and keeps rows distinct, so routing stays spread.
            let mixed = ab::konst(&[1, positions, m.d], DType::BF16, None)?;
            return Ok((ab::keep(&mixed, &[&up, normed])?, inject));
        }
        let width = down.shape()[down.shape().len() - 1];
        let int = |v: usize| (v as i32).to_le_bytes();
        let params = pack(&[
            int(m.d),
            int(m.hc),
            int(m.lowrank),
            int(width),
            int(positions),
        ]);
        let mut mid = self.mix_mid.launch(
            &[&down],
            &[
                bf16(vec![1, positions, m.lowrank]),
                bf16(vec![1, positions, m.hc]),
            ],
            &params,
            [width as u32, positions as u32, 1],
            [256.min(width) as u32, 1, 1],
        )?;
        let inject = mid.remove(1);
        let up = m.up.forward(&mid.remove(0))?;
        let mut mixed = self.mix_post.launch(
            &[&up, normed],
            &[bf16(vec![1, positions, m.d])],
            &params,
            [m.d as u32, positions as u32, 1],
            [256.min(m.d) as u32, 1, 1],
        )?;
        Ok((mixed.remove(0), inject))
    }
}

thread_local! {
    static SHARED: OnceCell<Fused> = const { OnceCell::new() };
}

/// Whether the fused kernels may replace op chains; `TACHYON_FUSED=0` keeps
/// every op-by-op path. The fused kernels are Metal: off on CUDA and CPU.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_FUSED").map_or(true, |v| v != "0") && tachyon_mlx::metal_available()
    })
}

/// One compiled library per thread, shared by every layer.
pub(crate) fn with_shared<T>(f: impl FnOnce(&Fused) -> R<T>) -> R<T> {
    SHARED.with(|cell| {
        if cell.get().is_none() {
            let fused = Fused::new()?;
            let _ = cell.set(fused);
        }
        f(cell.get().expect("fused kernels initialized"))
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::qwen4::cache::GdnState;
    use crate::qwen4::layers::{
        Mlp, Moe, RmsNorm, RmsNormGated, SwitchGlu, SwitchLinear, compute_g, inject_hyper,
    };
    use crate::qwen4::moe::{MoeConfig, RouterPolicy};
    use crate::qwen4::ops::reshape;

    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        pub(crate) fn unit(&mut self) -> f32 {
            (self.next() >> 8) as f32 / (1u32 << 24) as f32
        }
    }

    pub(crate) fn rand_bf16(shape: &[usize], rng: &mut Rng, lo: f32, hi: f32) -> MlxArray {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| lo + (hi - lo) * rng.unit()).collect();
        MlxArray::from_f32(shape, &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    pub(crate) fn linear(rng: &mut Rng, n: usize, k: usize) -> QuantLinear {
        let words: Vec<u8> = (0..n * k / 8)
            .flat_map(|_| rng.next().to_le_bytes())
            .collect();
        QuantLinear {
            weight: MlxArray::from_bytes(&[n, k / 8], DType::U32, &words).unwrap(),
            scales: rand_bf16(&[n, k / 64], rng, 0.002, 0.03),
            biases: Some(rand_bf16(&[n, k / 64], rng, -0.2, 0.0)),
            group_size: 64,
            bits: 4,
            mode: "affine".into(),
        }
    }

    pub(crate) fn mixer(rng: &mut Rng, combine: bool) -> GatedResidual {
        let (hc, d, lowrank) = (4usize, 2048usize, 256usize);
        let rows = lowrank + if combine { hc } else { 0 };
        GatedResidual {
            norm: RmsNorm {
                weight: rand_bf16(&[hc * d], rng, 0.4, 1.6),
                eps: 1e-6,
                group: Some(d),
            },
            down: linear(rng, rows, hc * d),
            up: linear(rng, hc * d, lowrank),
            hc,
            d,
            lowrank,
            combine,
        }
    }

    pub(crate) fn bits(a: &MlxArray) -> Vec<u32> {
        a.astype(DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    pub(crate) fn mismatches(got: &MlxArray, want: &MlxArray) -> usize {
        let (g, w) = (bits(got), bits(want));
        assert_eq!(g.len(), w.len());
        g.iter()
            .zip(&w)
            .filter(|(a, b)| {
                a != b && !(f32::from_bits(**a).is_nan() && f32::from_bits(**b).is_nan())
            })
            .count()
    }

    #[test]
    fn qmv_rows2_matches_one_row_products() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(11);
        with_shared(|fused| {
            for &(n, k) in &[
                (4096usize, 2048usize),
                (512, 2048),
                (2048, 4096),
                (2048, 512),
                (260, 8192),
                (1, 2048),
                (8192, 2048),
                (640, 2048),
            ] {
                let l = linear(&mut rng, n, k);
                assert!(qmv_rows_supported(&l));
                let x = rand_bf16(&[1, 2, k], &mut rng, -2.0, 2.0);
                let got = fused.qmv_rows2(&l, &x)?;
                for row in 0..2 {
                    let xr = x.slice(&[0, row, 0], &[1, row + 1, k as i32], &[1, 1, 1])?;
                    let want = l.forward(&xr.contiguous()?)?;
                    let gr = got.slice(&[0, row, 0], &[1, row + 1, n as i32], &[1, 1, 1])?;
                    assert_eq!(mismatches(&gr, &want), 0, "{n}x{k} row {row}");
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_mixer_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(7);
        with_shared(|fused| {
            for trial in 0..6 {
                let combine = trial != 5;
                let first = mixer(&mut rng, combine);
                assert!(mixer_supported(&first));
                let spread = [0.05f32, 1.0, 3.0, 12.0, 40.0, 1.0][trial];
                let hyper = rand_bf16(&[1, 1, 4 * 2048], &mut rng, -spread, spread);

                let (want_mixed, want_inject) = first.forward(&hyper, 1, 1)?;
                let normed = fused.norm(&first, &hyper)?;
                let (mixed, inject) = fused.mix(&first, &normed)?;
                assert_eq!(mismatches(&normed, &first.norm.forward(&hyper)?), 0);
                assert_eq!(mismatches(&mixed, &want_mixed), 0, "mixed, trial {trial}");
                let Some(want_inject) = want_inject else {
                    continue;
                };
                assert_eq!(
                    mismatches(&inject, &want_inject),
                    0,
                    "inject, trial {trial}"
                );

                let second = mixer(&mut rng, true);
                let x = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                let want_hyper = inject_hyper(&hyper, &x, &want_inject, 1, 1)?;
                let (want_mixed, want_inject) = second.forward(&want_hyper, 1, 1)?;
                let (next, normed) = fused.inject_norm(&second, &hyper, &x, &inject)?;
                let (mixed, inject) = fused.mix(&second, &normed)?;
                assert_eq!(mismatches(&next, &want_hyper), 0, "hyper, trial {trial}");
                assert_eq!(mismatches(&mixed, &want_mixed), 0, "mixed 2, trial {trial}");
                assert_eq!(
                    mismatches(&inject, &want_inject.expect("combining mixer")),
                    0,
                    "inject 2, trial {trial}"
                );
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_mixer_rows_match_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(19);
        with_shared(|fused| {
            for (trial, s) in [2usize, 17, 33, 100, 33].into_iter().enumerate() {
                let combine = trial != 4;
                let first = mixer(&mut rng, combine);
                let spread = [0.05f32, 1.0, 3.0, 40.0, 12.0][trial];
                let hyper = rand_bf16(&[1, s, 4 * 2048], &mut rng, -spread, spread);

                let (want_mixed, want_inject) = first.forward(&hyper, 1, s)?;
                let normed = fused.norm(&first, &hyper)?;
                let (mixed, inject) = fused.mix_rows(&first, &normed)?;
                assert_eq!(mismatches(&normed, &first.norm.forward(&hyper)?), 0);
                assert_eq!(mismatches(&mixed, &want_mixed), 0, "mixed, s {s}");
                assert_eq!(mixed.shape(), want_mixed.shape());
                let Some(want_inject) = want_inject else {
                    continue;
                };
                assert_eq!(mismatches(&inject, &want_inject), 0, "inject, s {s}");

                let second = mixer(&mut rng, true);
                let x = rand_bf16(&[1, s, 2048], &mut rng, -spread, spread);
                let want_hyper = inject_hyper(&hyper, &x, &want_inject, 1, s)?;
                let (want_mixed, want_inject) = second.forward(&want_hyper, 1, s)?;
                let (next, normed) = fused.inject_norm(&second, &hyper, &x, &inject)?;
                let (mixed, inject) = fused.mix_rows(&second, &normed)?;
                assert_eq!(mismatches(&next, &want_hyper), 0, "hyper, s {s}");
                assert_eq!(mismatches(&mixed, &want_mixed), 0, "mixed 2, s {s}");
                assert_eq!(
                    mismatches(&inject, &want_inject.expect("combining mixer")),
                    0,
                    "inject 2, s {s}"
                );
            }
            Ok(())
        })
        .unwrap();
    }

    pub(crate) fn gdn_layer(rng: &mut Rng, gate: OutputGate) -> GatedDeltaNet {
        gdn_layer_heads(rng, gate, 16, 32)
    }

    pub(crate) fn gdn_layer_heads(rng: &mut Rng, gate: OutputGate, n_k: usize, n_v: usize) -> GatedDeltaNet {
        let (hidden, dk, dv, kernel) = (2048usize, 128usize, 128usize, 4usize);
        let key_dim = n_k * dk;
        let value_dim = n_v * dv;
        let conv_dim = 2 * key_dim + value_dim;
        let a_log = rand_bf16(&[n_v], rng, -3.0, 1.0);
        let mut layer = GatedDeltaNet {
            n_k,
            n_v,
            dk,
            dv,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel: kernel,
            conv: rand_bf16(&[conv_dim, kernel, 1], rng, -0.6, 0.6),
            in_proj_qkv: linear(rng, conv_dim, hidden),
            in_proj_z: linear(rng, value_dim, hidden),
            in_proj_b: linear(rng, n_v, hidden),
            in_proj_a: linear(rng, n_v, hidden),
            dt_bias: rand_bf16(&[n_v], rng, -4.0, 4.0),
            exp_a: a_log.astype(DType::F32).unwrap().exp().unwrap(),
            a_log,
            norm: RmsNormGated {
                weight: rand_bf16(&[dv], rng, 0.4, 1.6),
                eps: 1e-6,
                gate,
            },
            out_proj: linear(rng, hidden, value_dim),
            fused: false,
            ane: None,
        };
        layer.fused = gdn_supported(&layer);
        layer
    }

    #[test]
    fn fused_gdn_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(11);
        with_shared(|fused| {
            for (trial, gate) in [OutputGate::Silu, OutputGate::Sigmoid, OutputGate::Silu]
                .into_iter()
                .enumerate()
            {
                let layer = gdn_layer(&mut rng, gate);
                assert!(layer.fused);
                let spread = [1.0f32, 0.05, 6.0][trial];
                let mut want_state = GdnState::default();
                let mut state = GdnState::default();
                let mut one_state = GdnState::default();
                for step in 0..5 {
                    let x = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                    let want = layer.forward_cached(&x, 1, 1, &mut want_state)?;
                    let got = layer.forward_fused_with(fused, &x, &mut state, false)?;
                    let one = layer.forward_fused_with(fused, &x, &mut one_state, true)?;
                    let at = format!("trial {trial} step {step}");
                    assert_eq!(mismatches(&got, &want), 0, "output, {at}");
                    assert_eq!(mismatches(&one, &want), 0, "one-dispatch output, {at}");
                    for (got, want, what) in [
                        (&one_state.conv, &want_state.conv, "conv"),
                        (&one_state.recurrent, &want_state.recurrent, "recurrent"),
                    ] {
                        let (got, want) = (got.as_ref().unwrap(), want.as_ref().unwrap());
                        assert_eq!(mismatches(got, want), 0, "one-dispatch {what} state, {at}");
                    }
                    assert_eq!(
                        mismatches(
                            state.conv.as_ref().unwrap(),
                            want_state.conv.as_ref().unwrap()
                        ),
                        0,
                        "conv state, {at}"
                    );
                    assert_eq!(
                        mismatches(
                            state.recurrent.as_ref().unwrap(),
                            want_state.recurrent.as_ref().unwrap()
                        ),
                        0,
                        "recurrent state, {at}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }

    /// `function` from a build of the library with each `(from, to)`
    /// replaced in its source; `from` must occur.
    fn kernel_variant(function: &str, subs: &[(&str, String)]) -> FusedKernel {
        let mut kernels = KERNELS.to_owned();
        let mut tag = String::new();
        for (from, to) in subs {
            assert!(kernels.contains(from), "{from} not in fused.metal");
            kernels = kernels.replace(from, to);
            tag.push('_');
            tag.extend(to.chars().filter(|c| c.is_ascii_alphanumeric()));
        }
        let source = format!("{METAL_PREAMBLE}\n{METAL_QUANTIZED}\n{kernels}");
        tachyon_mlx::fused_kernel(
            &format!("{LIBRARY}{tag}"),
            &source,
            function,
            MathMode::Safe,
        )
        .unwrap()
    }

    /// A `tachyon_gdn_decode` build with `simdgroups` simdgroups per
    /// threadgroup instead of `TQ_GDN_DECODE_SG`.
    fn gdn_decode_variant(simdgroups: usize) -> FusedKernel {
        kernel_variant(
            "tachyon_gdn_decode",
            &[(
                &format!("TQ_GDN_DECODE_SG = {GDN_DECODE_SIMDGROUPS};"),
                format!("TQ_GDN_DECODE_SG = {simdgroups};"),
            )],
        )
    }

    /// The three-dispatch chain `gdn_decode` replaces: `(out, conv, state)`.
    fn gdn_chain(
        fused: &Fused,
        g: &GatedDeltaNet,
        proj: &GdnProj,
        conv: &MlxArray,
        state: &MlxArray,
    ) -> R<GdnStep> {
        let pre = fused.gdn_pre(g, proj, conv)?;
        let (y, state) = crate::qwen4::gdn::with_shared(|k| {
            k.forward(
                &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, state, 1, 1, g.n_k, g.n_v, g.dk, g.dv,
            )
        })?;
        Ok(GdnStep {
            out: fused.gdn_out(g, &y, &proj.z)?,
            conv: pre.conv,
            state,
        })
    }

    /// `gdn_decode` against the chain it replaces (`gdn_pre`, the shared
    /// recurrence kernel, `gdn_out`): output, conv state and recurrent state
    /// bit for bit over chained steps, for every threadgroup size the kernel
    /// builds with and for 1, 2 and 4 value heads per key head.
    #[test]
    fn fused_gdn_decode_matches_chain() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(43);
        let variants: Vec<(usize, FusedKernel)> = [8usize, 4]
            .iter()
            .map(|&n| (n, gdn_decode_variant(n)))
            .collect();
        with_shared(|fused| {
            let cases = [
                (16usize, 32usize, OutputGate::Silu, 1.0f32, true),
                (16, 32, OutputGate::Sigmoid, 0.05, true),
                (16, 32, OutputGate::Silu, 6.0, false),
                (16, 32, OutputGate::Sigmoid, 40.0, true),
                (16, 32, OutputGate::Sigmoid, 0.0, true),
                (8, 32, OutputGate::Silu, 1.0, true),
                (32, 32, OutputGate::Sigmoid, 3.0, true),
            ];
            let mut compared = 0usize;
            for (case, &(n_k, n_v, gate, spread, warm)) in cases.iter().enumerate() {
                let layer = gdn_layer_heads(&mut rng, gate, n_k, n_v);
                assert!(layer.fused && gdn_decode_supported(&layer));
                let conv_shape = [1, layer.conv_kernel - 1, layer.conv_dim];
                let state_shape = [1, n_v, layer.dv, layer.dk];
                let (mut conv, mut state) = if warm {
                    let wide = spread.max(1.0);
                    (
                        rand_bf16(&conv_shape, &mut rng, -wide, wide),
                        rand_bf16(&state_shape, &mut rng, -0.5, 0.5).astype(DType::F32)?,
                    )
                } else {
                    (
                        MlxArray::zeros(&conv_shape, DType::BF16)?,
                        MlxArray::zeros(&state_shape, DType::F32)?,
                    )
                };
                for step in 0..4 {
                    let x = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                    let proj = fused.gdn_proj(&layer, &x)?;
                    let want = gdn_chain(fused, &layer, &proj, &conv, &state)?;
                    let at = format!("case {case} step {step}");
                    let out = want.out.astype(DType::F32)?.to_vec_f32()?;
                    assert!(
                        spread == 0.0 || out.iter().any(|v| v.is_finite() && *v != 0.0),
                        "degenerate output, {at}"
                    );
                    let mut builds = vec![(
                        GDN_DECODE_SIMDGROUPS,
                        fused.gdn_decode(&layer, &proj, &conv, &state)?,
                    )];
                    for (n, kernel) in &variants {
                        let params = fused.gdn_params(&layer);
                        builds.push((
                            *n,
                            gdn_decode_launch(kernel, *n, &params, &layer, &proj, &conv, &state)?,
                        ));
                    }
                    for (n, got) in &builds {
                        assert_eq!(mismatches(&got.out, &want.out), 0, "output sg{n}, {at}");
                        assert_eq!(mismatches(&got.conv, &want.conv), 0, "conv sg{n}, {at}");
                        assert_eq!(mismatches(&got.state, &want.state), 0, "state sg{n}, {at}");
                        compared += 1;
                    }
                    conv = want.conv;
                    state = want.state;
                }
            }
            eprintln!("gdn_decode: {compared} bit-exact steps against the chain");
            Ok(())
        })
        .unwrap();
    }

    /// One GDN layer's decode step on 30 synthetic layers at the real shapes
    /// (reads no weights): the three-dispatch chain against `gdn_decode` at
    /// each threadgroup size, as device time per layer and as the wall time
    /// of building and evaluating the 30 layers. Run with the production
    /// buffer caps:
    /// `MLX_MAX_MB_PER_BUFFER=2048 MLX_MAX_OPS_PER_BUFFER=60 cargo test
    /// --release -p tachyon-model gdn_decode_latency -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn gdn_decode_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use std::time::Instant;
        let mut rng = Rng(47);
        let hot = Hot::new();
        let n = 30usize;
        let layers: Vec<GatedDeltaNet> = (0..n)
            .map(|_| gdn_layer(&mut rng, OutputGate::Silu))
            .collect();
        for l in &layers {
            for q in [
                &l.in_proj_qkv,
                &l.in_proj_z,
                &l.in_proj_b,
                &l.in_proj_a,
                &l.out_proj,
            ] {
                eval_linear(q);
            }
            tachyon_mlx::eval(&[
                l.conv.try_clone().unwrap(),
                l.dt_bias.try_clone().unwrap(),
                l.exp_a.try_clone().unwrap(),
                l.norm.weight.try_clone().unwrap(),
            ])
            .unwrap();
        }
        let convs: Vec<MlxArray> = (0..n)
            .map(|_| rand_bf16(&[1, 3, 8192], &mut rng, -1.0, 1.0))
            .collect();
        let states: Vec<MlxArray> = (0..n)
            .map(|_| {
                rand_bf16(&[1, 32, 128, 128], &mut rng, -0.5, 0.5)
                    .astype(DType::F32)
                    .unwrap()
            })
            .collect();
        let x = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        let mut ready: Vec<MlxArray> = convs.iter().map(|a| a.try_clone().unwrap()).collect();
        ready.extend(states.iter().map(|a| a.try_clone().unwrap()));
        ready.push(x.try_clone().unwrap());
        tachyon_mlx::eval(&ready).unwrap();
        let variants: Vec<(usize, FusedKernel)> = [8usize, 4]
            .iter()
            .map(|&k| (k, gdn_decode_variant(k)))
            .collect();
        let reps: usize = std::env::var("TQ_REPEATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(7);
        with_shared(|fused| {
            type Chain<'a> = Box<dyn Fn(MlxArray) -> R<Vec<MlxArray>> + 'a>;
            let mut chains: Vec<(String, Chain)> = Vec::new();
            chains.push((
                "proj + out_proj only (2 dispatches)".into(),
                Box::new(|start: MlxArray| {
                    let mut cur = start;
                    for l in &layers {
                        let proj = fused.gdn_proj(l, &cur)?;
                        cur = l.out_proj.forward(&proj.z.reshape(&[1, 1, 4096])?)?;
                    }
                    Ok(vec![cur])
                }),
            ));
            chains.push((
                "chain: proj, pre, rec, out, out_proj (5)".into(),
                Box::new(|start: MlxArray| {
                    let mut cur = start;
                    let mut outs = Vec::new();
                    for (i, l) in layers.iter().enumerate() {
                        let proj = fused.gdn_proj(l, &cur)?;
                        let step = gdn_chain(fused, l, &proj, &convs[i], &states[i])?;
                        cur = l.out_proj.forward(&step.out)?;
                        outs.push(step.conv);
                        outs.push(step.state);
                    }
                    outs.push(cur);
                    Ok(outs)
                }),
            ));
            let mut kernels: Vec<(usize, &FusedKernel)> =
                vec![(GDN_DECODE_SIMDGROUPS, &fused.gdn_decode)];
            kernels.extend(variants.iter().map(|(k, v)| (*k, v)));
            for (sg, kernel) in kernels {
                let (layers, convs, states) = (&layers, &convs, &states);
                chains.push((
                    format!("fused sg{sg}: proj, decode, out_proj (3)"),
                    Box::new(move |start: MlxArray| {
                        let mut cur = start;
                        let mut outs = Vec::new();
                        for (i, l) in layers.iter().enumerate() {
                            let proj = fused.gdn_proj(l, &cur)?;
                            let params = fused.gdn_params(l);
                            let step = gdn_decode_launch(
                                kernel, sg, &params, l, &proj, &convs[i], &states[i],
                            )?;
                            cur = l.out_proj.forward(&step.out)?;
                            outs.push(step.conv);
                            outs.push(step.state);
                        }
                        outs.push(cur);
                        Ok(outs)
                    }),
                ));
            }
            let wall = |chain: &Chain| -> f64 {
                let mut runs = Vec::new();
                for i in 0..25 {
                    let t = Instant::now();
                    let outs = chain(x.try_clone().unwrap()).unwrap();
                    tachyon_mlx::eval(&outs).unwrap();
                    if i >= 4 {
                        runs.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                runs.sort_by(f64::total_cmp);
                runs[runs.len() / 2]
            };
            let mut device = vec![Vec::new(); chains.len()];
            let mut walls = vec![Vec::new(); chains.len()];
            for rep in 0..reps {
                println!("-- repeat {rep}");
                for (c, (name, chain)) in chains.iter().enumerate() {
                    device[c].push(hot.per_link(name, &x, n, chain));
                    walls[c].push(wall(chain) / n as f64);
                }
            }
            let stats = |v: &[f64]| -> (f64, f64, f64) {
                let mut v = v.to_vec();
                v.sort_by(f64::total_cmp);
                (v[v.len() / 2], v[0], v[v.len() - 1])
            };
            println!(
                "\n{:<44} {:>22} {:>22}",
                format!("per GDN layer, {reps} repeats"),
                "device us med [min,max]",
                "wall us med [min,max]"
            );
            for (c, (name, _)) in chains.iter().enumerate() {
                let (dm, dlo, dhi) = stats(&device[c]);
                let (wm, wlo, whi) = stats(&walls[c]);
                println!(
                    "{name:<44} {dm:>7.2} [{dlo:>6.2},{dhi:>6.2}] {wm:>7.2} [{wlo:>6.2},{whi:>6.2}]"
                );
            }
            Ok(())
        })
        .unwrap();
    }

    /// Each GDN decode phase alone, chained through its own carried state
    /// (conv state, recurrent state, z) so every link waits for the last:
    /// device time per link. Synthetic; reads no weights. `--ignored`.
    #[test]
    #[ignore]
    fn gdn_decode_parts_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(53);
        let hot = Hot::new();
        let n = 30usize;
        let layers: Vec<GatedDeltaNet> = (0..n)
            .map(|_| gdn_layer(&mut rng, OutputGate::Silu))
            .collect();
        let x = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        with_shared(|fused| {
            let mut keep = vec![x.try_clone()?];
            let mut projs = Vec::new();
            let mut pres = Vec::new();
            let mut ys = Vec::new();
            let conv0 = rand_bf16(&[1, 3, 8192], &mut rng, -1.0, 1.0);
            let state0 = rand_bf16(&[1, 32, 128, 128], &mut rng, -0.5, 0.5).astype(DType::F32)?;
            for l in &layers {
                let proj = fused.gdn_proj(l, &x)?;
                let pre = fused.gdn_pre(l, &proj, &conv0)?;
                let (y, _) = crate::qwen4::gdn::with_shared(|k| {
                    k.forward(
                        &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state0, 1, 1, 16, 32, 128, 128,
                    )
                })?;
                for a in [
                    &proj.qkv, &proj.z, &proj.b, &proj.a, &pre.q, &pre.k, &pre.v, &pre.g,
                    &pre.beta, &y,
                ] {
                    keep.push(a.try_clone()?);
                }
                projs.push(proj);
                pres.push(pre);
                ys.push(y);
            }
            keep.push(conv0.try_clone()?);
            keep.push(state0.try_clone()?);
            let states: Vec<MlxArray> = (0..n)
                .map(|_| {
                    rand_bf16(&[1, 32, 128, 128], &mut rng, -0.5, 0.5)
                        .astype(DType::F32)
                        .unwrap()
                })
                .collect();
            keep.extend(states.iter().map(|a| a.try_clone().unwrap()));
            tachyon_mlx::eval(&keep)?;
            let reps = 5;
            for rep in 0..reps {
                println!("-- repeat {rep}");
                hot.per_link("gdn_pre alone (conv chained)", &conv0, n, |start| {
                    let mut conv = start;
                    for (i, l) in layers.iter().enumerate() {
                        conv = fused.gdn_pre(l, &projs[i], &conv)?.conv;
                    }
                    Ok(vec![conv])
                });
                hot.per_link("recurrence alone (state chained)", &state0, n, |start| {
                    let mut st = start;
                    let mut outs = Vec::new();
                    for p in &pres {
                        let (y, next) = crate::qwen4::gdn::with_shared(|k| {
                            k.forward(&p.q, &p.k, &p.v, &p.g, &p.beta, &st, 1, 1, 16, 32, 128, 128)
                        })?;
                        outs.push(y);
                        st = next;
                    }
                    outs.push(st);
                    Ok(outs)
                });
                hot.per_link(
                    "recurrence alone (cold states, v <- y)",
                    &pres[0].v,
                    n,
                    |start| {
                        let mut v = start;
                        let mut outs = Vec::new();
                        for (i, p) in pres.iter().enumerate() {
                            let (y, next) = crate::qwen4::gdn::with_shared(|k| {
                                k.forward(
                                    &p.q, &p.k, &v, &p.g, &p.beta, &states[i], 1, 1, 16, 32, 128,
                                    128,
                                )
                            })?;
                            outs.push(next);
                            v = y;
                        }
                        outs.push(v);
                        Ok(outs)
                    },
                );
                hot.per_link("gdn_out alone (z chained)", &projs[0].z, n, |start| {
                    let mut z = start;
                    for (i, l) in layers.iter().enumerate() {
                        z = fused.gdn_out(l, &ys[i], &z)?.reshape(&[1, 1, 32, 128])?;
                    }
                    Ok(vec![z])
                });
                hot.per_link(
                    "gdn_decode alone (cold states, z <- out)",
                    &projs[0].z,
                    n,
                    |start| {
                        let mut z = start;
                        let mut outs = Vec::new();
                        for (i, l) in layers.iter().enumerate() {
                            let proj = GdnProj {
                                qkv: projs[i].qkv.try_clone()?,
                                z,
                                b: projs[i].b.try_clone()?,
                                a: projs[i].a.try_clone()?,
                            };
                            let step = fused.gdn_decode(l, &proj, &conv0, &states[i])?;
                            outs.push(step.conv);
                            outs.push(step.state);
                            z = step.out.reshape(&[1, 1, 32, 128])?;
                        }
                        outs.push(z);
                        Ok(outs)
                    },
                );
                hot.per_link(
                    "chain pre+rec+out (cold states, z <- out)",
                    &projs[0].z,
                    n,
                    |start| {
                        let mut z = start;
                        let mut outs = Vec::new();
                        for (i, l) in layers.iter().enumerate() {
                            let proj = GdnProj {
                                qkv: projs[i].qkv.try_clone()?,
                                z,
                                b: projs[i].b.try_clone()?,
                                a: projs[i].a.try_clone()?,
                            };
                            let step = gdn_chain(fused, l, &proj, &conv0, &states[i])?;
                            outs.push(step.conv);
                            outs.push(step.state);
                            z = step.out.reshape(&[1, 1, 32, 128])?;
                        }
                        outs.push(z);
                        Ok(outs)
                    },
                );
                hot.per_link("gdn_decode alone (state chained)", &state0, n, |start| {
                    let mut st = start;
                    let mut outs = Vec::new();
                    for (i, l) in layers.iter().enumerate() {
                        let step = fused.gdn_decode(l, &projs[i], &conv0, &st)?;
                        outs.push(step.out);
                        outs.push(step.conv);
                        st = step.state;
                    }
                    outs.push(st);
                    Ok(outs)
                });
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn mix_pair_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(23);
        with_shared(|fused| {
            for (trial, combine) in [true, false, true].into_iter().enumerate() {
                let m = mixer(&mut rng, combine);
                assert!(mixer_pair_supported(&m));
                let spread = [0.05f32, 1.0, 12.0][trial];
                let normed = rand_bf16(&[1, 2, 4 * 2048], &mut rng, -spread, spread);
                let (mixed, inject) = fused.mix_pair(&m, &normed)?;
                for r in 0..2i32 {
                    let row = |a: &MlxArray| -> MlxArray {
                        let w = a.shape()[2] as i32;
                        a.slice(&[0, r, 0], &[1, r + 1, w], &[1, 1, 1]).unwrap()
                    };
                    let (want_mixed, want_inject) = fused.mix(&m, &row(&normed).contiguous()?)?;
                    assert_eq!(
                        mismatches(&row(&mixed), &want_mixed),
                        0,
                        "mixed {trial} row {r}"
                    );
                    if combine {
                        assert_eq!(
                            mismatches(&row(&inject), &want_inject),
                            0,
                            "inject {trial} row {r}"
                        );
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn moe_pair_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(29);
        with_shared(|fused| {
            for (trial, spread) in [0.05f32, 1.0, 4.0, 1.0, 1.0].into_iter().enumerate() {
                let moe = moe_layer(&mut rng, 256, true);
                assert!(moe_supported(&moe));
                let a = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                let b = if trial >= 3 {
                    let near = [1.01f32, 1.0][trial - 3];
                    a.multiply(&MlxArray::full(&[1], near, DType::BF16)?)?
                } else {
                    rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread)
                };
                let x = tachyon_mlx::concatenate(&[&a, &b], 1)?;
                let y = fused.moe_pair(&moe, &x)?;
                for (r, one) in [&a, &b].into_iter().enumerate() {
                    let r = r as i32;
                    let got = y.slice(&[0, r, 0], &[1, r + 1, 2048], &[1, 1, 1])?;
                    let want = fused.moe(&moe, one)?;
                    assert_eq!(mismatches(&got, &want), 0, "trial {trial} row {r}");
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn gdn_pair_steps_match_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(37);
        with_shared(|fused| {
            for spread in [0.05f32, 1.0, 4.0] {
                let layer = gdn_layer(&mut rng, OutputGate::Silu);
                let (n_k, n_v, dk, dv) = (layer.n_k, layer.n_v, layer.dk, layer.dv);
                let x = rand_bf16(&[1, 2, 2048], &mut rng, -spread, spread);
                let conv0 = rand_bf16(
                    &[1, layer.conv_kernel - 1, layer.conv_dim],
                    &mut rng,
                    -spread,
                    spread,
                );
                let state0 =
                    rand_bf16(&[1, n_v, dv, dk], &mut rng, -0.5, 0.5).astype(DType::F32)?;
                let both = fused.gdn_proj_rows(&layer, &x, 2)?;
                let pre = fused.gdn_pre_rows(&layer, &both.qkv, &both.b, &both.a, &conv0, 1, 2)?;
                let (y, state2) = crate::qwen4::gdn::with_shared(|k| {
                    k.forward(
                        &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state0, 1, 2, n_k, n_v, dk, dv,
                    )
                })?;
                let out = fused.gdn_out(&layer, &y, &both.z)?;
                let row = |a: &MlxArray, r: i32| -> MlxArray {
                    let shape = a.shape();
                    let mut start = vec![0i32; shape.len()];
                    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    start[1] = r;
                    stop[1] = r + 1;
                    a.slice(&start, &stop, &vec![1; shape.len()]).unwrap()
                };
                let mut conv = conv0.try_clone()?;
                let mut state = state0.try_clone()?;
                for r in 0..2i32 {
                    let proj = GdnProj {
                        qkv: row(&both.qkv, r).contiguous()?,
                        z: row(&both.z, r).contiguous()?,
                        b: row(&both.b, r).contiguous()?,
                        a: row(&both.a, r).contiguous()?,
                    };
                    let p = fused.gdn_pre(&layer, &proj, &conv)?;
                    let (yr, next) = crate::qwen4::gdn::with_shared(|k| {
                        k.forward(
                            &p.q, &p.k, &p.v, &p.g, &p.beta, &state, 1, 1, n_k, n_v, dk, dv,
                        )
                    })?;
                    let o = fused.gdn_out(&layer, &yr, &proj.z)?;
                    assert_eq!(mismatches(&row(&out, r), &o), 0, "out {spread} row {r}");
                    conv = p.conv;
                    state = next;
                    if r == 0 {
                        let taps = layer.conv_kernel as i32;
                        let width = layer.conv_dim as i32;
                        let kept = conv0.slice(&[0, 1, 0], &[1, taps - 1, width], &[1, 1, 1])?;
                        let mid = tachyon_mlx::concatenate(&[&kept, &row(&both.qkv, 0)], 1)?;
                        assert_eq!(mismatches(&mid, &conv), 0, "conv after row 0, {spread}");
                    }
                }
                assert_eq!(mismatches(&pre.conv, &conv), 0, "conv {spread}");
                assert_eq!(mismatches(&state2, &state), 0, "state {spread}");
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn gdn_proj_pair_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(19);
        with_shared(|fused| {
            for spread in [0.05f32, 1.0, 6.0] {
                let layer = gdn_layer(&mut rng, OutputGate::Silu);
                let x = rand_bf16(&[1, 2, 2048], &mut rng, -spread, spread);
                let both = fused.gdn_proj_rows(&layer, &x, 2)?;
                for r in 0..2i32 {
                    let row = |a: &MlxArray| -> MlxArray {
                        let shape = a.shape();
                        let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                        let mut start = vec![0i32; shape.len()];
                        start[1] = r;
                        stop[1] = r + 1;
                        a.slice(&start, &stop, &vec![1; shape.len()]).unwrap()
                    };
                    let one = fused.gdn_proj(&layer, &row(&x).contiguous()?)?;
                    assert_eq!(mismatches(&row(&both.qkv), &one.qkv), 0, "qkv row {r}");
                    assert_eq!(mismatches(&row(&both.z), &one.z), 0, "z row {r}");
                    assert_eq!(mismatches(&row(&both.b), &one.b), 0, "b row {r}");
                    assert_eq!(mismatches(&row(&both.a), &one.a), 0, "a row {r}");
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_gdn_rows_match_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(23);
        with_shared(|fused| {
            for (trial, gate) in [OutputGate::Silu, OutputGate::Sigmoid, OutputGate::Silu]
                .into_iter()
                .enumerate()
            {
                let layer = gdn_layer(&mut rng, gate);
                assert!(layer.fused);
                let spread = [1.0f32, 0.05, 6.0][trial];
                let mut want_state = GdnState::default();
                let mut state = GdnState::default();
                for (step, s) in [33usize, 2, 17, 1, 100].into_iter().enumerate() {
                    let x = rand_bf16(&[1, s, 2048], &mut rng, -spread, spread);
                    let want = layer.forward_cached(&x, 1, s, &mut want_state)?;
                    let got = layer.forward_rows(fused, &x, 1, s, &mut state)?;
                    let at = format!("trial {trial} step {step} s {s}");
                    assert_eq!(got.shape(), want.shape(), "shape, {at}");
                    assert_eq!(mismatches(&got, &want), 0, "output, {at}");
                    assert_eq!(
                        mismatches(
                            state.conv.as_ref().unwrap(),
                            want_state.conv.as_ref().unwrap()
                        ),
                        0,
                        "conv state, {at}"
                    );
                    assert_eq!(
                        mismatches(
                            state.recurrent.as_ref().unwrap(),
                            want_state.recurrent.as_ref().unwrap()
                        ),
                        0,
                        "recurrent state, {at}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }

    const DECAY: &str = r#"
[[kernel]] void tachyon_test_decay(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* dt_bias [[buffer(1)]],
    const device float* exp_a [[buffer(2)]],
    device float* g [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const bfloat16_t xa = a[gid] + dt_bias[0];
  const bfloat16_t sp = tq_softplus(xa);
  const float scaled = static_cast<float>(sp) * exp_a[0];
  g[gid] = Exp()(scaled * -1.0f);
}
"#;

    #[test]
    fn fused_decay_matches_ops_on_every_bf16() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let n = 1usize << 16;
        let raw: Vec<u8> = (0..n as u32)
            .flat_map(|v| (v as u16).to_le_bytes())
            .collect();
        let a = MlxArray::from_bytes(&[n], DType::BF16, &raw).unwrap();
        let source = format!("{METAL_PREAMBLE}\n{METAL_QUANTIZED}\n{KERNELS}\n{DECAY}");
        let kernel = tachyon_mlx::fused_kernel(
            "tachyon_qwen4_fused_test_decay",
            &source,
            "tachyon_test_decay",
            MathMode::Safe,
        )
        .unwrap();
        for (bias, rate) in [(0.0f32, 1.0f32), (0.37, 0.05), (-2.5, 2.7), (3.0, 0.6)] {
            let dt_bias = MlxArray::from_f32(&[1], &[bias])
                .unwrap()
                .astype(DType::BF16)
                .unwrap();
            let exp_a = MlxArray::from_f32(&[1], &[rate]).unwrap();
            let got = kernel
                .launch(
                    &[&a, &dt_bias, &exp_a],
                    &[MetalOutput {
                        shape: vec![n],
                        dtype: DType::F32,
                    }],
                    &[],
                    [n as u32, 1, 1],
                    [256, 1, 1],
                )
                .unwrap();
            let want = compute_g(&exp_a, &a, &dt_bias).unwrap();
            assert_eq!(mismatches(&got[0], &want), 0, "bias {bias} rate {rate}");
        }
    }

    const GATES: &str = r#"
[[kernel]] void tachyon_test_gates(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* y [[buffer(1)]],
    device bfloat16_t* silu [[buffer(2)]],
    device bfloat16_t* inject [[buffer(3)]],
    device bfloat16_t* gate [[buffer(4)]],
    device bfloat16_t* mean [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  bfloat16_t v = x[gid];
  bfloat16_t d = v / y[0];
  bfloat16_t g = Sigmoid()(d);
  silu[gid] = d * g;
  inject[gid] = g * bfloat16_t(2.0f);
  gate[gid] = Sigmoid()(v);
  bfloat16_t total = v + bfloat16_t(0.0f);
  for (int s = 1; s < 4; s++) {
    total = (x[(gid + 7919 * s) & 65535] + bfloat16_t(0.0f)) + total;
  }
  mean[gid] = total * bfloat16_t(0.25f);
}
"#;

    #[test]
    fn fused_gates_match_ops_on_every_bf16() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let n = 1usize << 16;
        let raw: Vec<u8> = (0..n as u32)
            .flat_map(|v| (v as u16).to_le_bytes())
            .collect();
        let x = MlxArray::from_bytes(&[n], DType::BF16, &raw).unwrap();
        let four = MlxArray::from_f32(&[1], &[4.0])
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        let source = format!("{METAL_PREAMBLE}\n{GATES}");
        let kernel = tachyon_mlx::fused_kernel(
            "tachyon_qwen4_fused_test_gates",
            &source,
            "tachyon_test_gates",
            MathMode::Safe,
        )
        .unwrap();
        let got = kernel
            .launch(
                &[&x, &four],
                &[bf16(vec![n]), bf16(vec![n]), bf16(vec![n]), bf16(vec![n])],
                &[],
                [n as u32, 1, 1],
                [256, 1, 1],
            )
            .unwrap();
        let d = x.divide_scalar(4.0).unwrap();
        let silu = d.silu().unwrap();
        let inject = d.sigmoid().unwrap().multiply_scalar(2.0).unwrap();
        let gate = x.sigmoid().unwrap();
        assert_eq!(mismatches(&got[0], &silu), 0, "silu");
        assert_eq!(mismatches(&got[1], &inject), 0, "inject");
        assert_eq!(mismatches(&got[2], &gate), 0, "sigmoid");

        let host: Vec<u16> = (0..n as u32).map(|v| v as u16).collect();
        let mut rows = Vec::with_capacity(4 * n * 2);
        for s in 0..4usize {
            for i in 0..n {
                rows.extend_from_slice(&host[(i + 7919 * s) & 65535].to_le_bytes());
            }
        }
        let stacked = MlxArray::from_bytes(&[1, 1, 4, n], DType::BF16, &rows).unwrap();
        let mean = stacked.mean(&[2], false).unwrap();
        assert_eq!(mismatches(&got[3], &mean), 0, "mean");
    }

    pub(crate) const SPIN: &str = r#"
struct TqSpin { int iters; };

[[kernel]] void tachyon_test_spin(
    const device float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant TqSpin& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  float acc = in[gid];
  for (int i = 0; i < p.iters; i++) {
    acc = acc * 0.999f + 1e-3f;
  }
  out[gid] = acc;
}
"#;

    /// Chain latency on a busy GPU: a dependent dispatch costs several times
    /// more right after an idle period, so every chain starts behind ~16 ms of
    /// device work and reports what it adds to that.
    pub(crate) struct Hot {
        spin: FusedKernel,
        seed: MlxArray,
    }

    impl Hot {
        pub(crate) fn new() -> Self {
            let source = format!("{METAL_PREAMBLE}\n{SPIN}");
            let spin = tachyon_mlx::fused_kernel(
                "tachyon_qwen4_fused_test_spin",
                &source,
                "tachyon_test_spin",
                MathMode::Safe,
            )
            .unwrap();
            let seed = MlxArray::zeros(&[65536], DType::F32).unwrap();
            seed.eval().unwrap();
            Self { spin, seed }
        }

        /// `links` dependent spin kernels (about 2 ms each), submitted
        /// asynchronously: whatever is submitted after it queues behind.
        pub(crate) fn busy(&self, links: usize) -> MlxArray {
            let mut cur = self.seed.try_clone().unwrap();
            for _ in 0..links {
                cur = self
                    .spin
                    .launch(
                        &[&cur],
                        &[MetalOutput {
                            shape: vec![65536],
                            dtype: DType::F32,
                        }],
                        &20000i32.to_le_bytes(),
                        [65536, 1, 1],
                        [32, 1, 1],
                    )
                    .unwrap()
                    .remove(0);
            }
            cur
        }

        fn input(&self, base: &MlxArray) -> MlxArray {
            let mut cur = self.seed.try_clone().unwrap();
            for _ in 0..8 {
                cur = self
                    .spin
                    .launch(
                        &[&cur],
                        &[MetalOutput {
                            shape: vec![65536],
                            dtype: DType::F32,
                        }],
                        &20000i32.to_le_bytes(),
                        [65536, 1, 1],
                        [32, 1, 1],
                    )
                    .unwrap()
                    .remove(0);
            }
            let one = cur
                .slice(&[0], &[1], &[1])
                .unwrap()
                .astype(DType::BF16)
                .unwrap();
            base.multiply(&one).unwrap()
        }

        fn wait_us(outs: Vec<MlxArray>) -> f64 {
            let refs: Vec<&MlxArray> = outs.iter().collect();
            tachyon_mlx::async_eval(&refs).unwrap();
            let t = std::time::Instant::now();
            tachyon_mlx::eval(&outs).unwrap();
            t.elapsed().as_secs_f64() * 1e6
        }

        fn per_link(
            &self,
            name: &str,
            base: &MlxArray,
            links: usize,
            chain: impl Fn(MlxArray) -> R<Vec<MlxArray>>,
        ) -> f64 {
            let reps = 21;
            let (mut idle, mut full) = (Vec::new(), Vec::new());
            for _ in 0..reps {
                idle.push(Self::wait_us(vec![self.input(base)]));
                full.push(Self::wait_us(chain(self.input(base)).unwrap()));
            }
            idle.sort_by(f64::total_cmp);
            full.sort_by(f64::total_cmp);
            let each = (full[reps / 2] - idle[reps / 2]) / links as f64;
            println!("{name:<44} {each:>7.2} us per link");
            each
        }
    }

    /// `cargo test --release -p tachyon-model moe_pair_latency -- --ignored --nocapture`
    /// with `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` raised.
    #[test]
    #[ignore]
    fn moe_pair_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(31);
        let hot = Hot::new();
        let layers: Vec<Moe> = (0..4).map(|_| moe_layer(&mut rng, 256, true)).collect();
        let n = 24usize;
        let pair = rand_bf16(&[1, 2, 2048], &mut rng, -1.0, 1.0);
        let one = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        tachyon_mlx::eval(&[pair.try_clone().unwrap(), one.try_clone().unwrap()]).unwrap();
        with_shared(|fused| {
            for _ in 0..2 {
                hot.per_link("moe one row", &one, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        x = fused.moe(&layers[i % 4], &x)?;
                    }
                    Ok(vec![x])
                });
                hot.per_link("moe two rows, one after the other", &one, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        let y0 = fused.moe(&layers[i % 4], &x)?;
                        x = fused.moe(&layers[i % 4], &y0)?;
                    }
                    Ok(vec![x])
                });
                hot.per_link("route one row x2", &one, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        let (a, _) = fused.moe_route(&layers[i % 4], &x)?;
                        let (b, _) = fused.moe_route(&layers[i % 4], &x)?;
                        x = x.add(&a.add(&b)?.astype(DType::BF16)?.sum(&[-1], true)?)?;
                    }
                    Ok(vec![x])
                });
                hot.per_link("route pair", &pair, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        let (a, _) = fused.moe_route_pair(&layers[i % 4], &x)?;
                        x = x.add(&a.astype(DType::BF16)?.sum(&[-1], true)?)?;
                    }
                    Ok(vec![x])
                });
                let picks: Vec<(MlxArray, MlxArray)> = layers
                    .iter()
                    .map(|l| fused.moe_route(l, &one).unwrap())
                    .collect();
                let pair_picks: Vec<(MlxArray, MlxArray)> = layers
                    .iter()
                    .map(|l| fused.moe_route_pair(l, &pair).unwrap())
                    .collect();
                hot.per_link("experts one row x2", &one, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        let (idx, w) = &picks[i % 4];
                        let y = fused.moe_experts(&layers[i % 4], &x, idx, w)?;
                        x = fused.moe_experts(&layers[i % 4], &y, idx, w)?;
                    }
                    Ok(vec![x])
                });
                hot.per_link("experts pair", &pair, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        let (idx, w) = &pair_picks[i % 4];
                        x = fused.moe_experts_pair(&layers[i % 4], &x, idx, w)?;
                    }
                    Ok(vec![x])
                });
                hot.per_link("moe_pair", &pair, n, |start| {
                    let mut x = start;
                    for i in 0..n {
                        x = fused.moe_pair(&layers[i % 4], &x)?;
                    }
                    Ok(vec![x])
                });
            }
            Ok(())
        })
        .unwrap();
    }

    /// `cargo test --release -p tachyon-model fused_mixer_latency -- --ignored --nocapture`
    /// with `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` raised so a
    /// chain is one command buffer.
    #[test]
    #[ignore]
    fn fused_mixer_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(21);
        let hot = Hot::new();
        let n = 24usize;
        let mixers: Vec<GatedResidual> = (0..n).map(|_| mixer(&mut rng, true)).collect();
        for m in &mixers {
            tachyon_mlx::eval(&[
                m.down.weight.try_clone().unwrap(),
                m.down.scales.try_clone().unwrap(),
                m.down.biases.as_ref().unwrap().try_clone().unwrap(),
                m.up.weight.try_clone().unwrap(),
                m.up.scales.try_clone().unwrap(),
                m.up.biases.as_ref().unwrap().try_clone().unwrap(),
                m.norm.weight.try_clone().unwrap(),
            ])
            .unwrap();
        }
        let hyper = rand_bf16(&[1, 1, 8192], &mut rng, -3.0, 3.0);
        let x = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        let inject = rand_bf16(&[1, 1, 4], &mut rng, 0.5, 1.5);
        let low = rand_bf16(&[1, 1, 256], &mut rng, -1.0, 1.0);
        let gain = rand_bf16(&[1, 1, 4, 1], &mut rng, 0.9, 1.1);
        tachyon_mlx::eval(&[
            hyper.try_clone().unwrap(),
            x.try_clone().unwrap(),
            inject.try_clone().unwrap(),
            low.try_clone().unwrap(),
            gain.try_clone().unwrap(),
        ])
        .unwrap();
        with_shared(|fused| {
            let normed = fused.norm(&mixers[0], &hyper)?;
            normed.eval()?;
            let regroup = |a: &MlxArray, scale: &MlxArray| -> R<MlxArray> {
                a.reshape(&[1, 1, 4, 2048])?
                    .multiply(scale)?
                    .reshape(&[1, 1, 8192])
            };
            hot.per_link("mlx multiply (8192)", &hyper, n, |start| {
                let mut cur = start;
                for _ in 0..n {
                    cur = regroup(&cur, &gain)?;
                }
                Ok(vec![cur])
            });
            hot.per_link("inject_norm", &hyper, n, |start| {
                let mut cur = start;
                let mut last = None;
                for m in &mixers {
                    let (next, normed) = fused.inject_norm(m, &cur, &x, &inject)?;
                    cur = next;
                    last = Some(normed);
                }
                Ok(vec![cur, last.unwrap()])
            });
            hot.per_link("mix_down + multiply", &normed, n, |start| {
                let mut cur = start;
                let mut last = None;
                for m in &mixers {
                    let (low, inject) = fused.mix_down(m, &cur)?;
                    cur = regroup(&cur, &inject.reshape(&[1, 1, 4, 1])?)?;
                    last = Some(low);
                }
                Ok(vec![cur, last.unwrap()])
            });
            hot.per_link("mix_up", &low, n, |start| {
                let mut cur = start;
                for m in &mixers {
                    let mixed = fused.mix_up(m, &cur, &normed)?;
                    cur = mixed.slice(&[0, 0, 0], &[1, 1, 256], &[1, 1, 1])?;
                }
                Ok(vec![cur])
            });
            hot.per_link("whole mixer (inject_norm, down, up)", &hyper, n, |start| {
                let mut cur = start;
                let mut pending: Option<(MlxArray, MlxArray)> = None;
                for m in &mixers {
                    let (next, normed) = match pending.take() {
                        Some((x, inject)) => fused.inject_norm(m, &cur, &x, &inject)?,
                        None => {
                            let normed = fused.norm(m, &cur)?;
                            (cur, normed)
                        }
                    };
                    pending = Some(fused.mix(m, &normed)?);
                    cur = next;
                }
                let (x, inject) = pending.unwrap();
                Ok(vec![cur, x, inject])
            });
            Ok(())
        })
        .unwrap();
    }

    const CONTRACT: &str = r#"
[[kernel]] void tachyon_test_contract(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device float* c [[buffer(2)]],
    device float* expr [[buffer(3)]],
    device float* stmt [[buffer(4)]],
    device float* cast [[buffer(5)]],
    device float* accum [[buffer(6)]],
    device float* fused [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  expr[gid] = a[gid] * b[gid] + c[gid];
  float p = a[gid] * b[gid];
  stmt[gid] = p + c[gid];
  float q = as_type<float>(as_type<uint>(a[gid] * b[gid]));
  cast[gid] = q + c[gid];
  float acc = c[gid];
  acc += a[gid] * b[gid];
  accum[gid] = acc;
  fused[gid] = fma(a[gid], b[gid], c[gid]);
}
"#;

    /// The rounding rule the kernels rely on to copy MLX's rounding points:
    /// in `MathMode::Safe` a product and a sum in one expression (also `+=`)
    /// contract to `fma`, while a product kept in a named value, or passed
    /// through a bit cast, is rounded before the sum.
    #[test]
    fn metal_contraction_rules() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let n = 1usize << 14;
        let mut rng = Rng(5);
        let mut vals = |lo: f32, hi: f32| -> Vec<f32> {
            (0..n).map(|_| lo + (hi - lo) * rng.unit()).collect()
        };
        let (a, b, c) = (vals(-2.0, 2.0), vals(-2.0, 2.0), vals(-1.0, 1.0));
        let arr = |v: &[f32]| MlxArray::from_f32(&[n], v).unwrap();
        let source = format!("{METAL_PREAMBLE}\n{CONTRACT}");
        let f32_out = || MetalOutput {
            shape: vec![n],
            dtype: DType::F32,
        };
        let kernel = tachyon_mlx::fused_kernel(
            "tachyon_qwen4_fused_test_contract",
            &source,
            "tachyon_test_contract",
            MathMode::Safe,
        )
        .unwrap();
        let got = kernel
            .launch(
                &[&arr(&a), &arr(&b), &arr(&c)],
                &[f32_out(), f32_out(), f32_out(), f32_out(), f32_out()],
                &[],
                [n as u32, 1, 1],
                [256, 1, 1],
            )
            .unwrap();
        let plain: Vec<u32> = (0..n).map(|i| (a[i] * b[i] + c[i]).to_bits()).collect();
        let fused: Vec<u32> = (0..n).map(|i| a[i].mul_add(b[i], c[i]).to_bits()).collect();
        assert_ne!(plain, fused, "the inputs must tell the two roundings apart");
        let rules = [
            ("expr", &fused),
            ("stmt", &plain),
            ("cast", &plain),
            ("accum", &fused),
            ("fma", &fused),
        ];
        for ((name, want), out) in rules.iter().zip(&got) {
            let bits: Vec<u32> = out
                .to_vec_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert!(bits == **want, "{name}: contraction rule changed");
        }
    }

    pub(crate) fn linear_range(
        rng: &mut Rng,
        shape: &[usize],
        k: usize,
        scales: (f32, f32),
        biases: (f32, f32),
    ) -> QuantLinear {
        let rows: usize = shape.iter().product();
        let words: Vec<u8> = (0..rows * k / 8)
            .flat_map(|_| rng.next().to_le_bytes())
            .collect();
        let dims = |last: usize| -> Vec<usize> { shape.iter().copied().chain([last]).collect() };
        QuantLinear {
            weight: MlxArray::from_bytes(&dims(k / 8), DType::U32, &words).unwrap(),
            scales: rand_bf16(&dims(k / 64), rng, scales.0, scales.1),
            biases: Some(rand_bf16(&dims(k / 64), rng, biases.0, biases.1)),
            group_size: 64,
            bits: 4,
            mode: "affine".into(),
        }
    }

    pub(crate) fn moe_layer(rng: &mut Rng, experts: usize, tame: bool) -> Moe {
        let (hidden, inner, top_k) = (2048usize, 512usize, 8usize);
        let (s, b) = if tame {
            ((0.003, 0.005), (-0.034, -0.026))
        } else {
            ((0.002, 0.03), (-0.2, 0.0))
        };
        let gate = rand_bf16(&[experts, hidden], rng, -0.05, 0.05);
        let gate_t = gate.transpose(&[1, 0]).unwrap();
        let mut lin = |shape: &[usize], k: usize| linear_range(rng, shape, k, s, b);
        let gate_proj = SwitchLinear {
            w: lin(&[experts, inner], hidden),
            hidden: inner,
        };
        let up_proj = SwitchLinear {
            w: lin(&[experts, inner], hidden),
            hidden: inner,
        };
        let down_proj = SwitchLinear {
            w: lin(&[experts, hidden], inner),
            hidden: inner,
        };
        Moe {
            top_k,
            gate,
            gate_t,
            switch: SwitchGlu::new(gate_proj, up_proj, down_proj),
            shared: Mlp {
                gate: lin(&[inner], hidden),
                up: lin(&[inner], hidden),
                down: lin(&[hidden], inner),
            },
            shared_gate: lin(&[1], hidden),
            cfg: MoeConfig::default(),
        }
    }

    pub(crate) fn eval_linear(l: &QuantLinear) {
        tachyon_mlx::eval(&[
            l.weight.try_clone().unwrap(),
            l.scales.try_clone().unwrap(),
            l.biases.as_ref().unwrap().try_clone().unwrap(),
        ])
        .unwrap();
    }

    pub(crate) fn eval_moe(moe: &Moe) {
        tachyon_mlx::eval(&[moe.gate.try_clone().unwrap()]).unwrap();
        for l in [
            &moe.switch.gate.w,
            &moe.switch.up.w,
            &moe.switch.down.w,
            &moe.shared.gate,
            &moe.shared.up,
            &moe.shared.down,
            &moe.shared_gate,
        ] {
            eval_linear(l);
        }
    }

    fn router(rng: &mut Rng, kind: usize) -> MlxArray {
        let (experts, hidden) = (256usize, 2048usize);
        let mut rows: Vec<Vec<f32>> = (0..experts)
            .map(|_| (0..hidden).map(|_| 0.1 * rng.unit() - 0.05).collect())
            .collect();
        match kind {
            1 => {
                for group in [&[10usize, 11, 200][..], &[50, 120, 121, 255], &[0, 128]] {
                    let lead: Vec<f32> = rows[group[0]].iter().map(|v| v * 4.0).collect();
                    for &r in group {
                        rows[r] = lead.clone();
                    }
                }
            }
            2 => {
                let (a, b) = (rows[0].clone(), rows[1].clone());
                for (r, row) in rows.iter_mut().enumerate() {
                    *row = if r % 2 == 0 { a.clone() } else { b.clone() };
                }
            }
            3 => {
                let a = rows[0].clone();
                for row in rows.iter_mut() {
                    *row = a.clone();
                }
            }
            _ => {}
        }
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        MlxArray::from_f32(&[experts, hidden], &flat)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    fn ids(a: &MlxArray) -> Vec<i32> {
        a.astype(DType::I32).unwrap().to_vec_i32().unwrap()
    }

    fn topk_ops(logits: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let neg = logits.multiply_scalar(-1.0)?;
        let idx = neg
            .argpartition(7, 2)?
            .slice(&[0, 0, 0], &[1, 1, 8], &[1, 1, 1])?;
        let weight = logits.take_along_axis(&idx, 2)?.softmax(2)?;
        Ok((idx, weight))
    }

    #[test]
    fn fused_moe_wsum_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(51);
        let (d, k) = (2048usize, 8usize);
        with_shared(|fused| {
            for s in [8usize, 33, 100] {
                let rows = s * k;
                let wide: Vec<f32> = (0..rows * d)
                    .map(|_| {
                        let sign = if rng.next() % 2 == 0 { 1.0 } else { -1.0 };
                        sign * 10f32.powf(6.0 * rng.unit() - 3.0)
                    })
                    .collect();
                let down = MlxArray::from_f32(&[rows, d], &wide)?.astype(DType::BF16)?;
                let mut perm: Vec<u32> = (0..rows as u32).collect();
                for i in (1..rows).rev() {
                    perm.swap(i, rng.next() as usize % (i + 1));
                }
                let bytes: Vec<u8> = perm.iter().flat_map(|v| v.to_le_bytes()).collect();
                let inverse = MlxArray::from_bytes(&[rows], DType::U32, &bytes)?;
                let raw: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
                let w = MlxArray::from_f32(&[1, s, k], &raw)?.softmax(2)?;
                let share = rand_bf16(&[1, s, 1], &mut rng, 0.0, 1.0);
                let shared = rand_bf16(&[1, s, d], &mut rng, -4.0, 4.0);
                let back = reshape(&down.take(&inverse, 0)?, &[1, s, k, d])?;
                let routed = back
                    .multiply(&reshape(&w, &[1, s, k, 1])?)?
                    .sum(&[2], false)?
                    .astype(DType::BF16)?;
                let want = routed.add(&share.multiply(&shared)?)?;
                let got = fused.moe_wsum(&down, &inverse, &w, &share, &shared, s, d, k)?;
                assert_eq!(mismatches(&got, &want), 0, "weighted sum, {s} positions");
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_ngram_index_matches_host() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use crate::qwen4::layers::{NGramEmbedding, NGramTable};
        use crate::qwen4::weights::QuantEmbedding;

        let fused = Fused::new().unwrap();
        let mut rng = Rng(11);
        for trial in 0..40 {
            let size = 2 + trial % 3;
            let heads_per_ngram = 1 + trial % 4;
            let heads = (size - 1) * heads_per_ngram;
            let vocab_sizes: Vec<usize> = (0..heads)
                .map(|_| 1 + (rng.next() as usize) % 5_000_000)
                .collect();
            let mut offsets = Vec::with_capacity(heads);
            let mut total = 0usize;
            for rows in &vocab_sizes {
                offsets.push(total);
                total += rows;
            }
            let wide = trial % 2 == 1;
            let multipliers: Vec<i64> = (0..size)
                .map(|_| {
                    let low = i64::from(rng.next()) | 1;
                    if wide {
                        (i64::from(rng.next()) << 32) | low
                    } else {
                        low
                    }
                })
                .collect();
            let eos = 248_044u32;
            let cfg = NgramConfig {
                size,
                heads_per_ngram,
                heads,
                head_dim: 8,
                vocab_sizes,
                offsets,
                multipliers,
                eos,
            };
            assert!(ngram_supported(&cfg), "trial {trial}");
            let table = QuantEmbedding {
                weight: MlxArray::zeros(&[1, 1], DType::U32).unwrap(),
                scales: MlxArray::zeros(&[1, 1], DType::BF16).unwrap(),
                biases: None,
                group_size: 64,
                bits: 4,
                mode: "affine".into(),
            };
            let host = NGramEmbedding {
                table: NGramTable::Device(table),
                cfg: cfg.clone(),
            };
            for case in 0..12 {
                let pick = |rng: &mut Rng| match rng.next() % 5 {
                    0 => eos,
                    _ => rng.next() % 248_320,
                };
                let history: Vec<u32> = (0..size - 1).map(|_| pick(&mut rng)).collect();
                let token = if case == 0 { eos } else { pick(&mut rng) };
                let want = host.indices(&[token], &history, 1, 1).unwrap();
                let lazy = MlxArray::from_bytes(&[], DType::U32, &token.to_le_bytes()).unwrap();
                let got = fused
                    .ngram_index(&cfg, &lazy, &history)
                    .unwrap()
                    .to_vec_i32()
                    .unwrap();
                assert_eq!(
                    got, want,
                    "trial {trial} case {case}: {token} after {history:?}"
                );
            }
        }
    }

    #[test]
    fn fused_topk_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(17);
        with_shared(|fused| {
            for trial in 0..60 {
                let levels = [0usize, 3, 17, 200][trial % 4];
                let scale = [1.0f32, 1e-3, 30.0, 1e-30, 1e-42][trial % 5];
                let mut vals: Vec<f32> = (0..256)
                    .map(|_| {
                        let u = rng.unit() * 2.0 - 1.0;
                        let v = if levels == 0 {
                            u
                        } else {
                            (u * levels as f32).round() / levels as f32
                        };
                        v * scale
                    })
                    .collect();
                if trial % 3 == 0 {
                    for v in vals.iter_mut().step_by(7) {
                        *v *= -0.0;
                    }
                }
                let logits = MlxArray::from_f32(&[1, 1, 256], &vals)?;
                let (want_idx, want_weight) = topk_ops(&logits)?;
                let got = fused.moe_topk.launch(
                    &[&logits],
                    &[
                        MetalOutput {
                            shape: vec![1, 1, 8],
                            dtype: DType::U32,
                        },
                        MetalOutput {
                            shape: vec![1, 1, 8],
                            dtype: DType::F32,
                        },
                    ],
                    &[],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
                assert_eq!(ids(&got[0]), ids(&want_idx), "ids, trial {trial}");
                assert_eq!(
                    mismatches(&got[1], &want_weight),
                    0,
                    "weights, trial {trial}"
                );
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_moe_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(13);
        let mut moe = moe_layer(&mut rng, 256, false);
        with_shared(|fused| {
            for kind in 0..4 {
                if kind > 0 {
                    moe.gate = router(&mut rng, kind);
                    moe.gate_t = moe.gate.transpose(&[1, 0])?;
                }
                assert!(moe_supported(&moe));
                for step in 0..6 {
                    let spread = [0.05f32, 1.0, 3.0, 12.0, 1.0, 0.0][step];
                    let x = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                    let at = format!("router {kind} step {step}");
                    let logits = x.astype(DType::F32)?.matmul(&moe.gate_t)?;
                    let (want_idx, want_weight) = topk_ops(&logits)?;
                    let (idx, weight) = fused.moe_route(&moe, &x)?;
                    assert_eq!(ids(&idx), ids(&want_idx), "ids, {at}");
                    assert_eq!(mismatches(&weight, &want_weight), 0, "weights, {at}");
                    let want = moe.forward(&x, 1, 1)?;
                    let got = fused.moe(&moe, &x)?;
                    assert_eq!(mismatches(&got, &want), 0, "output, {at}");
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn fused_moe_rows_match_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use crate::qwen4::moe::sort_routed_rows;

        let mut rng = Rng(29);
        let mut moe = moe_layer(&mut rng, 256, false);
        let (d, k) = (2048usize, 8usize);
        with_shared(|fused| {
            for (case, &s) in [33usize, 2, 8, 100, 127, 33].iter().enumerate() {
                let kind = case % 4;
                if kind > 0 {
                    moe.gate = router(&mut rng, kind);
                    moe.gate_t = moe.gate.transpose(&[1, 0])?;
                }
                let spread = [1.0f32, 0.05, 3.0, 12.0][case % 4];
                let x = rand_bf16(&[1, s, d], &mut rng, -spread, spread);
                let at = format!("{s} positions, router {kind}");
                let logits = x.astype(DType::F32)?.matmul(&moe.gate_t)?;
                let idx = logits.multiply_scalar(-1.0)?.argpartition(7, 2)?.slice(
                    &[0, 0, 0],
                    &[1, s as i32, 8],
                    &[1, 1, 1],
                )?;
                let w = logits.take_along_axis(&idx, 2)?.softmax(2)?;
                let w4 = reshape(&w, &[1, s, k, 1])?;
                let shared = moe.shared.forward(&x)?;
                let share = moe.shared_gate.forward(&x)?.sigmoid()?;
                let gated = share.multiply(&shared)?;
                let combine = |experts: &MlxArray| -> R<MlxArray> {
                    experts
                        .multiply(&w4)?
                        .sum(&[2], false)?
                        .astype(DType::BF16)?
                        .add(&gated)
                };
                let plain = moe
                    .switch
                    .forward(&x, &idx, 1, s, k, &RouterPolicy::parity())?;
                let want = combine(&plain)?;
                let sorted = sort_routed_rows(&idx, 1, s, k)?;
                let source = sorted.order.floor_divide_scalar(k as f32)?;
                let x_in = reshape(
                    &reshape(&x, &[s, 1, d])?.take(&source, 0)?,
                    &[1, s, k, 1, d],
                )?;
                let sw = &moe.switch;
                let up = sw.up.forward(&x_in, &sorted.indices, true)?;
                let gate = sw.gate.forward(&x_in, &sorted.indices, true)?;
                let act = gate.silu()?.multiply(&up)?;
                let down = reshape(&sw.down.forward(&act, &sorted.indices, true)?, &[s * k, d])?;
                let back = reshape(&down.take(&sorted.inverse, 0)?, &[1, s, k, d])?;
                assert_eq!(mismatches(&combine(&back)?, &want), 0, "sorted ops, {at}");
                let got = fused.moe_rows(&moe, &x, &logits, &share, &shared)?;
                assert_eq!(mismatches(&got, &want), 0, "output, {at}");
            }
            Ok(())
        })
        .unwrap();
    }

    /// One decode MoE geometry: router rows a simdgroup, gate/up rows a
    /// simdgroup, down columns a threadgroup, and the kernels built for it.
    struct MoeGeometry {
        label: String,
        route_rows: usize,
        gate_up_rows: usize,
        down_cols: usize,
        route: Option<FusedKernel>,
        gate_up: Option<FusedKernel>,
        down: Option<FusedKernel>,
    }

    impl MoeGeometry {
        /// The default geometry with at most one constant changed: `which`
        /// 0 router rows, 1 gate/up rows, 2 down columns.
        fn one(which: usize, value: usize) -> Self {
            let mut g = Self {
                label: String::new(),
                route_rows: ROUTE_ROWS,
                gate_up_rows: GATE_UP_ROWS,
                down_cols: MOE_COLS,
                route: None,
                gate_up: None,
                down: None,
            };
            let (name, constant, default, function) = [
                (
                    "route rows",
                    "TQ_ROUTE_ROWS",
                    ROUTE_ROWS,
                    "tachyon_moe_route",
                ),
                (
                    "gate_up rows",
                    "TQ_GATE_UP_ROWS",
                    GATE_UP_ROWS,
                    "tachyon_moe_gate_up",
                ),
                ("down cols", "TQ_MOE_COLS", MOE_COLS, "tachyon_moe_down"),
            ][which];
            g.label = format!(
                "{name} {value}{}",
                if value == default { " (default)" } else { "" }
            );
            if value == default {
                return g;
            }
            let kernel = Some(kernel_variant(
                function,
                &[(
                    &format!("{constant} = {default};"),
                    format!("{constant} = {value};"),
                )],
            ));
            match which {
                0 => (g.route_rows, g.route) = (value, kernel),
                1 => (g.gate_up_rows, g.gate_up) = (value, kernel),
                _ => (g.down_cols, g.down) = (value, kernel),
            }
            g
        }

        /// `(logits, act, share, out)` of one decode position.
        fn run(&self, fused: &Fused, m: &Moe, x: &MlxArray) -> R<[MlxArray; 4]> {
            let route = self.route.as_ref().unwrap_or(&fused.moe_route);
            let logits = moe_route_launch(route, self.route_rows, m, x)?;
            let (idx, weight) = fused.moe_topk_one(m, &logits)?;
            let gate_up = self.gate_up.as_ref().unwrap_or(&fused.moe_gate_up);
            let w = RoutedWeights::of(m);
            let (act, share) = moe_gate_up_launch(gate_up, self.gate_up_rows, m, w, x, &idx)?;
            let down = self.down.as_ref().unwrap_or(&fused.moe_down);
            let out = moe_down_launch(down, self.down_cols, m, w, &idx, &weight, &act, &share)?;
            Ok([logits, act, share, out])
        }
    }

    fn moe_sweep() -> Vec<MoeGeometry> {
        let mut all = vec![MoeGeometry::one(0, ROUTE_ROWS)];
        for (which, values) in [[1usize, 4, 8], [1, 4, 8], [1, 2, 8]].iter().enumerate() {
            all.extend(values.iter().map(|&v| MoeGeometry::one(which, v)));
        }
        all
    }

    /// Every geometry of the decode MoE sweep keeps each output row's
    /// reduction, so its logits, activations, shared gate and output must
    /// equal the default kernels' bit for bit, and the output the op path's.
    #[test]
    fn fused_moe_geometry_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(59);
        let mut moe = moe_layer(&mut rng, 256, false);
        let sweep = moe_sweep();
        with_shared(|fused| {
            let mut compared = 0usize;
            for kind in 0..4 {
                if kind > 0 {
                    moe.gate = router(&mut rng, kind);
                    moe.gate_t = moe.gate.transpose(&[1, 0])?;
                }
                for (step, spread) in [0.05f32, 1.0, 12.0, 0.0].into_iter().enumerate() {
                    let x = rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread);
                    let want = moe.forward(&x, 1, 1)?;
                    let base = sweep[0].run(fused, &moe, &x)?;
                    assert_eq!(
                        mismatches(&base[3], &want),
                        0,
                        "default, router {kind} step {step}"
                    );
                    for g in &sweep[1..] {
                        let got = g.run(fused, &moe, &x)?;
                        let at = format!("{}, router {kind} step {step}", g.label);
                        for (part, name) in ["logits", "act", "share", "out"].iter().enumerate() {
                            assert_eq!(mismatches(&got[part], &base[part]), 0, "{name}, {at}");
                        }
                        assert_eq!(mismatches(&got[3], &want), 0, "out vs ops, {at}");
                        compared += 1;
                    }
                }
            }
            eprintln!("moe geometry: {compared} bit-exact variant steps");
            Ok(())
        })
        .unwrap();
    }

    /// The decode MoE layer (route, top-k, gate_up, down with the combine)
    /// for each geometry of the sweep, one constant at a time, as device time
    /// per layer over 24 chained layers on four synthetic MoE blocks at the
    /// real shapes (reads no weights). The default runs twice per repeat for
    /// the A/A noise. With the production buffer caps:
    /// `MLX_MAX_MB_PER_BUFFER=2048 MLX_MAX_OPS_PER_BUFFER=60 cargo test
    /// --release -p tachyon-model fused_moe_geometry_latency -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn fused_moe_geometry_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(61);
        let hot = Hot::new();
        let layers: Vec<Moe> = (0..4).map(|_| moe_layer(&mut rng, 256, true)).collect();
        for l in &layers {
            eval_moe(l);
        }
        let n = 24usize;
        let x = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        x.eval().unwrap();
        let mut sweep = moe_sweep();
        sweep.insert(1, MoeGeometry::one(0, ROUTE_ROWS));
        sweep[1].label = "default again (A/A)".into();
        let reps: usize = std::env::var("TQ_REPEATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(7);
        with_shared(|fused| {
            let mut times = vec![Vec::new(); sweep.len()];
            for rep in 0..reps {
                println!("-- repeat {rep}");
                for k in 0..sweep.len() {
                    let at = (k + rep) % sweep.len();
                    let g = &sweep[at];
                    times[at].push(hot.per_link(&g.label, &x, n, |start| {
                        let mut cur = start;
                        for i in 0..n {
                            cur = g.run(fused, &layers[i % 4], &cur)?.into_iter().last().unwrap();
                        }
                        Ok(vec![cur])
                    }));
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            println!(
                "\n{:<26} {:>24} {:>28}",
                format!("MoE layer, {reps} repeats"),
                "device us med [min,max]",
                "paired diff vs default [min,max]"
            );
            for (k, g) in sweep.iter().enumerate() {
                let mut own = times[k].clone();
                let (lo, hi) = (
                    own.iter().copied().fold(f64::MAX, f64::min),
                    own.iter().copied().fold(f64::MIN, f64::max),
                );
                let mid = median(&mut own);
                let mut diff: Vec<f64> = times[k].iter().zip(&times[0]).map(|(a, b)| a - b).collect();
                let (dlo, dhi) = (
                    diff.iter().copied().fold(f64::MAX, f64::min),
                    diff.iter().copied().fold(f64::MIN, f64::max),
                );
                let dmid = median(&mut diff);
                println!(
                    "{:<26} {mid:>8.2} [{lo:>6.2},{hi:>6.2}] {dmid:>+9.2} [{dlo:>+7.2},{dhi:>+7.2}]",
                    g.label
                );
            }
            Ok(())
        })
        .unwrap();
    }

    /// `cargo test --release -p tachyon-model fused_moe_rows_latency -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fused_moe_rows_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use crate::qwen4::moe::sort_routed_rows;
        use std::time::Instant;

        let mut rng = Rng(41);
        let moe = moe_layer(&mut rng, 256, true);
        eval_moe(&moe);
        let (d, k) = (2048usize, 8usize);
        let time = |name: &str, f: &dyn Fn() -> R<Vec<MlxArray>>| {
            let reps = 10;
            let mut runs = Vec::new();
            for i in 0..7 {
                let t = Instant::now();
                let mut outs = Vec::new();
                for _ in 0..reps {
                    outs.extend(f().unwrap());
                }
                tachyon_mlx::eval(&outs).unwrap();
                if i >= 2 {
                    runs.push(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
                }
            }
            runs.sort_by(f64::total_cmp);
            println!("{name:<40} {:>8.3} ms", runs[runs.len() / 2]);
        };
        with_shared(|fused| {
            for s in [33usize, 100] {
                let x = rand_bf16(&[1, s, d], &mut rng, -1.0, 1.0);
                let logits = x.astype(DType::F32)?.matmul(&moe.gate_t)?;
                let shared = moe.shared.forward(&x)?;
                let share = moe.shared_gate.forward(&x)?.sigmoid()?;
                tachyon_mlx::eval(&[
                    x.try_clone()?,
                    logits.try_clone()?,
                    shared.try_clone()?,
                    share.try_clone()?,
                ])?;
                let idx = logits.multiply_scalar(-1.0)?.argpartition(7, 2)?.slice(
                    &[0, 0, 0],
                    &[1, s as i32, 8],
                    &[1, 1, 1],
                )?;
                let w = logits.take_along_axis(&idx, 2)?.softmax(2)?;
                let sorted = sort_routed_rows(&idx, 1, s, k)?;
                let source = sorted.order.floor_divide_scalar(k as f32)?;
                let x_in = reshape(
                    &reshape(&x, &[s, 1, d])?.take(&source, 0)?,
                    &[1, s, k, 1, d],
                )?;
                tachyon_mlx::eval(&[
                    idx.try_clone()?,
                    w.try_clone()?,
                    sorted.indices.try_clone()?,
                    sorted.inverse.try_clone()?,
                    x_in.try_clone()?,
                ])?;
                let sw = &moe.switch;
                let act = sw
                    .gate
                    .forward(&x_in, &sorted.indices, true)?
                    .silu()?
                    .multiply(&sw.up.forward(&x_in, &sorted.indices, true)?)?;
                tachyon_mlx::eval(&[act.try_clone()?])?;
                println!("-- {s} positions");
                time("mlx: gather gate+up+silu (sorted)", &|| {
                    let g = sw.gate.forward(&x_in, &sorted.indices, true)?;
                    let u = sw.up.forward(&x_in, &sorted.indices, true)?;
                    Ok(vec![g.silu()?.multiply(&u)?])
                });
                time("mlx: gather down (sorted)", &|| {
                    Ok(vec![sw.down.forward(&act, &sorted.indices, true)?])
                });
                let topk = || {
                    fused.moe_topk_rows.launch(
                        &[&logits],
                        &[
                            MetalOutput {
                                shape: vec![s, k],
                                dtype: DType::U32,
                            },
                            MetalOutput {
                                shape: vec![s, k],
                                dtype: DType::F32,
                            },
                        ],
                        &[],
                        [1024 * s as u32, 1, 1],
                        [1024, 1, 1],
                    )
                };
                let picked = topk()?;
                tachyon_mlx::eval(&picked)?;
                time("fused: topk rows", &|| topk());
                time("mlx: router topk+softmax", &|| {
                    let idx = logits.multiply_scalar(-1.0)?.argpartition(7, 2)?.slice(
                        &[0, 0, 0],
                        &[1, s as i32, 8],
                        &[1, 1, 1],
                    )?;
                    Ok(vec![logits.take_along_axis(&idx, 2)?.softmax(2)?, idx])
                });
                time("fused: moe_rows (grouped)", &|| {
                    Ok(vec![fused.moe_rows(&moe, &x, &logits, &share, &shared)?])
                });
                time("mlx: whole sorted path (no shared)", &|| {
                    let idx = logits.multiply_scalar(-1.0)?.argpartition(7, 2)?.slice(
                        &[0, 0, 0],
                        &[1, s as i32, 8],
                        &[1, 1, 1],
                    )?;
                    let w = logits.take_along_axis(&idx, 2)?.softmax(2)?;
                    let sorted = sort_routed_rows(&idx, 1, s, k)?;
                    let source = sorted.order.floor_divide_scalar(k as f32)?;
                    let x_in = reshape(
                        &reshape(&x, &[s, 1, d])?.take(&source, 0)?,
                        &[1, s, k, 1, d],
                    )?;
                    let g = sw.gate.forward(&x_in, &sorted.indices, true)?;
                    let u = sw.up.forward(&x_in, &sorted.indices, true)?;
                    let a = g.silu()?.multiply(&u)?;
                    let dn = sw.down.forward(&a, &sorted.indices, true)?;
                    Ok(vec![fused.moe_wsum(
                        &dn,
                        &sorted.inverse,
                        &w,
                        &share,
                        &shared,
                        s,
                        d,
                        k,
                    )?])
                });
            }
            Ok(())
        })
        .unwrap();
    }

    /// `cargo test --release -p tachyon-model fused_moe_latency -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fused_moe_latency() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(33);
        let hot = Hot::new();
        let n = 12usize;
        let moe = moe_layer(&mut rng, 256, true);
        eval_moe(&moe);
        let x = rand_bf16(&[1, 1, 2048], &mut rng, -1.0, 1.0);
        let picks: Vec<u8> = [3u32, 250, 17, 99, 128, 64, 200, 31]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let idx = MlxArray::from_bytes(&[1, 1, 8], DType::U32, &picks).unwrap();
        tachyon_mlx::eval(&[x.try_clone().unwrap(), idx.try_clone().unwrap()]).unwrap();
        let policy = RouterPolicy::parity();
        hot.per_link("mlx astype + multiply", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                let one = cur
                    .slice(&[0, 0, 0], &[1, 1, 1], &[1, 1, 1])?
                    .astype(DType::F32)?;
                cur = cur.multiply(&one.astype(DType::BF16)?)?;
            }
            Ok(vec![cur])
        });
        hot.per_link("moe ops", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                cur = moe.forward(&cur, 1, 1)?;
            }
            Ok(vec![cur])
        });
        hot.per_link("router ops (+ astype, multiply)", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                let logits = cur.astype(DType::F32)?.matmul(&moe.gate_t)?;
                let neg = logits.multiply_scalar(-1.0)?;
                let idx = neg
                    .argpartition(7, 2)?
                    .slice(&[0, 0, 0], &[1, 1, 8], &[1, 1, 1])?;
                let w = logits.take_along_axis(&idx, 2)?.softmax(2)?;
                let one = w.slice(&[0, 0, 0], &[1, 1, 1], &[1, 1, 1])?;
                cur = cur.multiply(&one.astype(DType::BF16)?)?;
            }
            Ok(vec![cur])
        });
        hot.per_link("router logits (+ astype, multiply)", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                let logits = cur.astype(DType::F32)?.matmul(&moe.gate_t)?;
                let one = logits.slice(&[0, 0, 0], &[1, 1, 1], &[1, 1, 1])?;
                cur = cur.multiply(&one.astype(DType::BF16)?)?;
            }
            Ok(vec![cur])
        });
        hot.per_link("switch ops", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                let experts = moe.switch.forward(&cur, &idx, 1, 1, 8, &policy)?;
                cur = experts
                    .slice(&[0, 0, 0, 0], &[1, 1, 1, 2048], &[1, 1, 1, 1])?
                    .reshape(&[1, 1, 2048])?;
            }
            Ok(vec![cur])
        });
        hot.per_link("switch gate + up + act", &x, n, |start| {
            let mut cur = start;
            let x5 = |a: &MlxArray| a.reshape(&[1, 1, 1, 1, 2048]);
            for _ in 0..n {
                let up = moe.switch.up.forward(&x5(&cur)?, &idx, false)?;
                let gate = moe.switch.gate.forward(&x5(&cur)?, &idx, false)?;
                let act = gate.silu()?.multiply(&up)?;
                let four = tachyon_mlx::concatenate(&[&act, &act, &act, &act], 4)?;
                cur = four
                    .slice(&[0, 0, 0, 0, 0], &[1, 1, 1, 1, 2048], &[1, 1, 1, 1, 1])?
                    .reshape(&[1, 1, 2048])?;
            }
            Ok(vec![cur])
        });
        hot.per_link("shared ops", &x, n, |start| {
            let mut cur = start;
            for _ in 0..n {
                cur = moe.shared.forward(&cur)?;
            }
            Ok(vec![cur])
        });
        let weight =
            MlxArray::from_f32(&[1, 1, 8], &[0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05]).unwrap();
        weight.eval().unwrap();
        with_shared(|fused| {
            hot.per_link("moe fused", &x, n, |start| {
                let mut cur = start;
                for _ in 0..n {
                    cur = fused.moe(&moe, &cur)?;
                }
                Ok(vec![cur])
            });
            hot.per_link("route fused (+ astype, multiply)", &x, n, |start| {
                let mut cur = start;
                for _ in 0..n {
                    let (_, w) = fused.moe_route(&moe, &cur)?;
                    let one = w.slice(&[0, 0, 0], &[1, 1, 1], &[1, 1, 1])?;
                    cur = cur.multiply(&one.astype(DType::BF16)?)?;
                }
                Ok(vec![cur])
            });
            hot.per_link("experts fused", &x, n, |start| {
                let mut cur = start;
                for _ in 0..n {
                    cur = fused.moe_experts(&moe, &cur, &idx, &weight)?;
                }
                Ok(vec![cur])
            });
            Ok(())
        })
        .unwrap();
    }
}
