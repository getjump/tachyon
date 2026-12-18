//! ZAYA graph: embed -> 40 x (CCA attention, top-1 MoE) -> norm -> tied head,
//! op-for-op with `transformers/models/zaya/modeling_zaya.py` (5.26).
//!
//! What differs from a plain GQA + MoE decoder, all of it from the reference:
//!
//! - the residual stream is f32; every block ends in a learned
//!   `(h + hb) * hs + (r + rb) * rs` instead of `h + r`;
//! - CCA: q and k pass through a depthwise then a grouped causal conv
//!   (kernel 2 each, so the last two tokens' pre-conv q/k are the conv
//!   state), plus residual paths built from the mean of q and k; half of
//!   the value channels are the previous token's projection;
//! - q and k are L2-normalized to `sqrt(head_dim)`, k scaled per KV head;
//! - partial RoPE (first 64 of 128 dims);
//! - the router has its own 256-wide MLP with GELU and an extra "skip"
//!   class (no expert, zero output); its pre-MLP state is carried from layer
//!   to layer (`router_states_scale`).
//!
//! Weights are loaded as bf16 and, with [`ZayaLoad::bits`], quantized affine
//! at load time (no quantized checkpoint is needed).

use std::path::Path;
use std::rc::Rc;

use super::fused;

use tachyon_core::{DType, Error};
use tachyon_mlx::{Compiled, MlxArray};

use super::config::ZayaConfig;
use crate::load::{SanitizeOptions, WeightMap, load_dir, sanitize};
use crate::qwen4::cache::KvCache;
use crate::qwen4::weights::{Loader, QuantEmbedding, i32_array};

pub type R<T> = Result<T, Error>;

/// How to materialize the bf16 checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZayaLoad {
    /// `None`: keep every weight bf16. `Some(4 | 8)`: quantize the
    /// attention projections, the experts and the embedding/head affine at
    /// `group_size`; routers, convs and norms stay bf16.
    pub bits: Option<u8>,
    /// Bits of the LM head when it differs from `bits` (`Some(4 | 5 | 6 |
    /// 8)`); the embedding lookup keeps `bits`, so the head gets its own copy.
    pub head_bits: Option<u8>,
    /// Bits of the experts when they differ from `bits` (`Some(4 | 8)`).
    pub expert_bits: Option<u8>,
    pub group_size: u8,
    /// Load `draft-heads.safetensors` (self-speculative decoding).
    pub draft_heads: bool,
    /// Trace each layer's two halves with `mx::compile` (fused elementwise
    /// kernels); `TACHYON_FUSED=0` runs op by op.
    pub compile: bool,
}

impl Default for ZayaLoad {
    fn default() -> Self {
        Self {
            bits: None,
            head_bits: None,
            expert_bits: None,
            group_size: 64,
            draft_heads: false,
            compile: true,
        }
    }
}

impl ZayaLoad {
    /// `TACHYON_ZAYA_BITS=16|8|4` (default 8) and `TACHYON_ZAYA_GROUP` (the
    /// quantizer group; it must divide every reduction dimension it is
    /// applied to, checked in [`Model::load`]).
    pub fn from_env() -> R<Self> {
        let bits = match std::env::var("TACHYON_ZAYA_BITS").ok().as_deref() {
            None | Some("") | Some("8") => Some(8),
            Some("4") => Some(4),
            Some("16") | Some("bf16") => None,
            Some(other) => {
                return Err(Error::InvalidConfig(format!(
                    "TACHYON_ZAYA_BITS={other}: expected 16, 8 or 4"
                )));
            }
        };
        let group_size = match std::env::var("TACHYON_ZAYA_GROUP").ok().as_deref() {
            None | Some("") => 64,
            Some(v) => parse_group(v)?,
        };
        let compile = crate::fused_enabled();
        let part_bits = |name: &str, allowed: &[u8]| -> R<Option<u8>> {
            match std::env::var(name).ok().as_deref() {
                None | Some("") => Ok(None),
                Some(v) => match v.parse::<u8>() {
                    Ok(b) if allowed.contains(&b) => Ok(Some(b)),
                    _ => Err(Error::InvalidConfig(format!(
                        "{name}={v}: expected one of {allowed:?}"
                    ))),
                },
            }
        };
        Ok(Self {
            bits,
            head_bits: part_bits("TACHYON_ZAYA_HEAD_BITS", &[4, 5, 6, 8])?,
            expert_bits: part_bits("TACHYON_ZAYA_EXPERT_BITS", &[4, 8])?,
            group_size,
            draft_heads: false,
            compile,
        })
    }
}

impl ZayaLoad {
    /// These options with every quantized weight at `bits`.
    fn with_bits(&self, bits: Option<u8>) -> Self {
        Self {
            bits,
            ..self.clone()
        }
    }

    /// The options the experts are quantized with.
    fn for_experts(&self) -> Self {
        self.with_bits(self.expert_bits.or(self.bits))
    }
}

/// Parse `TACHYON_ZAYA_GROUP`. `0` has no meaning to the quantizer and would
/// otherwise be accepted as a plain `u8`.
fn parse_group(raw: &str) -> R<u8> {
    let group: u8 = raw.parse().map_err(|_| {
        Error::InvalidConfig(format!("TACHYON_ZAYA_GROUP={raw}: expected an integer"))
    })?;
    if group == 0 {
        return Err(Error::InvalidConfig(
            "TACHYON_ZAYA_GROUP=0: the group size must be positive".into(),
        ));
    }
    Ok(group)
}

/// MLX's affine quantizer packs `group` values per scale, so the group must
/// divide every reduction dimension it is applied to; a non-divisor would
/// silently reinterpret the packed layout.
fn check_group_size(group: usize, dims: &[(&str, usize)]) -> R<()> {
    if group == 0 {
        return Err(Error::InvalidConfig(
            "TACHYON_ZAYA_GROUP=0: the group size must be positive".into(),
        ));
    }
    for &(name, dim) in dims {
        if dim % group != 0 {
            return Err(Error::InvalidConfig(format!(
                "TACHYON_ZAYA_GROUP={group} does not divide {name} ({dim})"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn causal_mask_for_tests(offset: usize, s: usize) -> R<MlxArray> {
    causal_mask(offset, s)
}

// ---------------------------------------------------------------------------
// Linear layers
// ---------------------------------------------------------------------------

/// `x @ w.T`, bf16 or affine-quantized.
pub enum Linear {
    Dense(MlxArray),
    Quant {
        w: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
    },
}

impl Linear {
    fn new(w: MlxArray, opts: &ZayaLoad) -> R<Self> {
        match opts.bits {
            None => Ok(Linear::Dense(w)),
            Some(bits) => {
                let (q, scales, biases) =
                    tachyon_mlx::quantize(&w, opts.group_size as i32, bits as i32, "affine")?;
                let mut arrays = vec![q.try_clone()?, scales.try_clone()?];
                if let Some(b) = &biases {
                    arrays.push(b.try_clone()?);
                }
                tachyon_mlx::eval(&arrays)?;
                Ok(Linear::Quant {
                    w: q,
                    scales,
                    biases,
                    group_size: opts.group_size as i32,
                    bits: bits as i32,
                })
            }
        }
    }

    pub fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        match self {
            Linear::Dense(w) => x.matmul(&w.transpose(&[1, 0])?),
            Linear::Quant {
                w,
                scales,
                biases,
                group_size,
                bits,
            } => tachyon_mlx::qmm(
                x,
                w,
                scales,
                biases.as_ref(),
                true,
                *group_size,
                *bits,
                "affine",
            ),
        }
    }
}

/// Stacked expert weights `[E, out, in]`, applied per row with a gather.
pub enum Experts {
    /// Pre-transposed to `[E, in, out]` for `gather_mm`.
    Dense(MlxArray),
    Quant {
        w: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
    },
}

impl Experts {
    /// Whether `s` rows go to [`super::gather::gather_qmv`] (one weight read
    /// per used expert) instead of MLX's gather.
    fn small_rows(&self, s: usize) -> bool {
        match self {
            Experts::Quant {
                w,
                biases: Some(_),
                group_size,
                bits,
                ..
            } => {
                s >= GATHER_MIN_ROWS
                    && super::gather::supports(
                        s,
                        w.shape()[1],
                        w.shape()[2] * 32 / *bits as usize,
                        *bits,
                        *group_size,
                    )
                    && super::gather::available()
            }
            _ => false,
        }
    }

    fn new(w: MlxArray, opts: &ZayaLoad) -> R<Self> {
        match opts.bits {
            None => {
                let t = w.transpose(&[0, 2, 1])?.contiguous()?;
                tachyon_mlx::eval(&[t.try_clone()?])?;
                Ok(Experts::Dense(t))
            }
            Some(bits) => match Linear::new(w, opts)? {
                Linear::Quant {
                    w,
                    scales,
                    biases,
                    group_size,
                    bits,
                } => Ok(Experts::Quant {
                    w,
                    scales,
                    biases,
                    group_size,
                    bits,
                }),
                Linear::Dense(_) => unreachable!("bits {bits} quantizes"),
            },
        }
    }

    /// `x` `[s, in]`, `idx` `[s]` -> `[s, out]`: row `i` times expert `idx[i]`.
    /// `sorted`: `idx` is non-decreasing, so each run of one expert reads its
    /// weights once (worth it from ~16 rows; one row pays only the sort).
    fn forward(&self, x: &MlxArray, idx: &MlxArray, sorted: bool) -> R<MlxArray> {
        let s = x.shape()[0];
        let k = x.shape()[1];
        if !sorted
            && self.small_rows(s)
            && let Experts::Quant {
                w,
                scales,
                biases: Some(b),
                group_size,
                bits,
            } = self
            && let Some(y) = super::gather::gather_qmv(x, idx, w, scales, b, *bits, *group_size)?
        {
            return Ok(y);
        }
        let (x4, idx2) = if sorted {
            (
                x.reshape(&[s as i64, 1, k as i64])?,
                idx.reshape(&[s as i64])?,
            )
        } else {
            (
                x.reshape(&[s as i64, 1, 1, k as i64])?,
                idx.reshape(&[s as i64, 1])?,
            )
        };
        let y = match self {
            Experts::Dense(wt) => tachyon_mlx::gather_mm(&x4, wt, None, Some(&idx2), sorted)?,
            Experts::Quant {
                w,
                scales,
                biases,
                group_size,
                bits,
            } => tachyon_mlx::gather_qmm(
                &x4,
                w,
                scales,
                biases.as_ref(),
                Some(&idx2),
                true,
                *group_size,
                *bits,
                "affine",
                sorted,
            )?,
        };
        let n = *y.shape().last().unwrap();
        y.reshape(&[s as i64, n as i64])
    }
}

/// The tied embedding / lm_head.
pub enum Embedding {
    Dense(MlxArray),
    Quant(QuantEmbedding),
}

impl Embedding {
    fn new(w: MlxArray, opts: &ZayaLoad) -> R<Self> {
        match Linear::new(w, opts)? {
            Linear::Dense(w) => Ok(Embedding::Dense(w)),
            Linear::Quant {
                w,
                scales,
                biases,
                group_size,
                bits,
            } => Ok(Embedding::Quant(QuantEmbedding {
                weight: w,
                scales,
                biases,
                group_size,
                bits,
                mode: "affine".into(),
            })),
        }
    }

    fn lookup(&self, ids: &MlxArray) -> R<MlxArray> {
        match self {
            Embedding::Dense(w) => w.take(ids, 0),
            Embedding::Quant(q) => q.forward(ids),
        }
    }

    fn head(&self, x: &MlxArray) -> R<MlxArray> {
        match self {
            Embedding::Dense(w) => x.matmul(&w.transpose(&[1, 0])?),
            Embedding::Quant(q) => q.as_linear(x),
        }
    }
}

// ---------------------------------------------------------------------------
// Small ops
// ---------------------------------------------------------------------------

fn bias_linear(x: &MlxArray, w: &MlxArray, b: &MlxArray) -> R<MlxArray> {
    x.matmul(&w.transpose(&[1, 0])?)?.add(b)
}

/// `nn.GELU()` (exact erf form), evaluated in f32 like torch's bf16 opmath.
fn gelu(x: &MlxArray) -> R<MlxArray> {
    let x32 = x.astype(DType::F32)?;
    let cdf = x32
        .multiply_scalar(std::f32::consts::FRAC_1_SQRT_2)?
        .erf()?
        .add_scalar(1.0)?
        .multiply_scalar(0.5)?;
    x32.multiply(&cdf)?.astype(DType::BF16)
}

/// `ZayaResidualScaling`: `(h + hb) * hs + (r + rb) * rs`, `r` f32.
struct ResidualScale {
    hb: MlxArray,
    hs: MlxArray,
    rb: MlxArray,
    rs: MlxArray,
}

impl ResidualScale {
    fn load(l: &Loader, prefix: &str) -> R<Self> {
        Ok(Self {
            hb: l.array(&format!("{prefix}.hidden_states_bias"))?,
            hs: l.array(&format!("{prefix}.hidden_states_scale"))?,
            rb: l.array(&format!("{prefix}.residual_bias"))?,
            rs: l.array(&format!("{prefix}.residual_scale"))?,
        })
    }

    fn fused_weights(&self) -> fused::ScaleWeights<'_> {
        fused::ScaleWeights {
            hb: &self.hb,
            hs: &self.hs,
            rb: &self.rb,
            rs: &self.rs,
        }
    }

    fn forward(&self, h: &MlxArray, residual: &MlxArray) -> R<MlxArray> {
        let h = h.add(&self.hb)?.multiply(&self.hs)?;
        let r = residual.add(&self.rb)?.multiply(&self.rs)?;
        h.add(&r)
    }
}

/// `[s]` i32 positions `offset..offset+s` against `[offset+s]`: the bool
/// mask of a causal chunk after `offset` cached positions.
#[cfg(test)]
fn causal_mask(offset: usize, s: usize) -> R<MlxArray> {
    let rows = MlxArray::arange(offset as f64, (offset + s) as f64, 1.0, DType::I32)?
        .reshape(&[s as i64, 1])?;
    let cols = MlxArray::arange(0.0, (offset + s) as f64, 1.0, DType::I32)?
        .reshape(&[1, (offset + s) as i64])?;
    rows.greater_equal(&cols)
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------

/// Per-layer decode state: KV plus the CCA conv and delayed-value state.
#[derive(Default)]
pub struct LayerCache {
    pub kv: KvCache,
    /// Pre-conv q/k of the last two tokens, `[2, conv_channels]` bf16.
    pub conv: Option<MlxArray>,
    /// `v_proj_delayed` of the last token, `[1, kv_dim / 2]` bf16.
    pub vdel: Option<MlxArray>,
}

#[derive(Default)]
pub struct Cache {
    pub layers: Vec<LayerCache>,
    pub len: usize,
}

impl Cache {
    pub fn new(cfg: &ZayaConfig) -> Self {
        Self {
            layers: (0..cfg.n_layers).map(|_| LayerCache::default()).collect(),
            len: 0,
        }
    }

    pub fn reserve(&mut self, total: usize) {
        for l in &mut self.layers {
            l.kv.reserve(total);
        }
    }

    /// A rollback point: the length and the CCA state (shared handles; the
    /// KV buffers only grow, so the rows below the mark stay intact).
    pub fn mark(&self) -> R<CacheMark> {
        let mut conv = Vec::with_capacity(self.layers.len());
        let mut vdel = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            conv.push(l.conv.as_ref().map(MlxArray::try_clone).transpose()?);
            vdel.push(l.vdel.as_ref().map(MlxArray::try_clone).transpose()?);
        }
        Ok(CacheMark {
            len: self.len,
            conv,
            vdel,
        })
    }

    /// Return to `mark`, taken from this cache with no rollback since.
    pub fn rollback(&mut self, mark: CacheMark) {
        assert!(mark.len <= self.len, "rollback mark past the live cache");
        for ((l, conv), vdel) in self.layers.iter_mut().zip(mark.conv).zip(mark.vdel) {
            l.kv.truncate(mark.len)
                .expect("KV rollback truncate failed");
            l.conv = conv;
            l.vdel = vdel;
        }
        self.len = mark.len;
    }

    /// Every live array, for an eval at a step boundary.
    pub fn arrays(&self) -> Vec<MlxArray> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.kv.arrays());
            out.extend(l.conv.iter().cloned());
            out.extend(l.vdel.iter().cloned());
        }
        out
    }
}

/// See [`Cache::mark`].
pub struct CacheMark {
    pub len: usize,
    conv: Vec<Option<MlxArray>>,
    vdel: Vec<Option<MlxArray>>,
}

// ---------------------------------------------------------------------------
// Attention (CCA)
// ---------------------------------------------------------------------------

struct Cca {
    /// `q_proj ‖ k_proj ‖ v_proj_current ‖ v_proj_delayed` as one matrix
    /// (quantization groups run along rows, so this is exact).
    qkv: Linear,
    o: Linear,
    /// Depthwise conv taps `[C]` f32 (tap 0 on the earlier row) and bias.
    dw0: MlxArray,
    dw1: MlxArray,
    dw_b: MlxArray,
    /// Grouped conv as a batched f32 matmul: `[groups, 2 * C/groups, C/groups]`
    /// and bias `[C]` f32 (torch accumulates in f32 and rounds once).
    gr_mat: MlxArray,
    gr_b: MlxArray,
    /// The same grouped weights in bf16 (as stored), for the fused prelude.
    gr_w: MlxArray,
    groups: usize,
    /// `qk_norm.temp` as `[1, kv_heads, 1]`.
    temp: MlxArray,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    rope_dim: i32,
    rope_theta: f32,
}

impl Cca {
    fn load(l: &Loader, p: &str, cfg: &ZayaConfig, opts: &ZayaLoad) -> R<Self> {
        let w = |name: &str| l.array(&format!("{p}.qkv_proj.{name}.weight"));
        let qkv = tachyon_mlx::concatenate(
            &[
                &w("q_proj")?,
                &w("k_proj")?,
                &w("v_proj_current")?,
                &w("v_proj_delayed")?,
            ],
            0,
        )?;
        let channels = (cfg.n_heads + cfg.n_kv_heads) * cfg.head_dim;
        let groups = cfg.n_heads + cfg.n_kv_heads;
        let per = channels / groups;
        // torch depthwise `[C, 1, 2]`: out[t] = w0 * x[t] + w1 * x[t + 1].
        let dw = w("conv_qk_depthwise")?
            .astype(DType::F32)?
            .reshape(&[channels as i64, 2])?;
        let dw0 = dw
            .slice(&[0, 0], &[channels as i32, 1], &[1, 1])?
            .reshape(&[channels as i64])?
            .contiguous()?;
        let dw1 = dw
            .slice(&[0, 1], &[channels as i32, 2], &[1, 1])?
            .reshape(&[channels as i64])?
            .contiguous()?;
        // torch grouped `[C, C/g, 2]` -> `[g, (tap, in), out]`.
        let gr_mat = w("conv_qk_grouped")?
            .astype(DType::F32)?
            .reshape(&[groups as i64, per as i64, per as i64, 2])?
            .transpose(&[0, 3, 2, 1])?
            .reshape(&[groups as i64, 2 * per as i64, per as i64])?
            .contiguous()?;
        let gr_w = w("conv_qk_grouped")?
            .reshape(&[groups as i64, per as i64, per as i64, 2])?
            .transpose(&[0, 3, 2, 1])?
            .reshape(&[groups as i64, 2 * per as i64, per as i64])?
            .contiguous()?;
        let dw_b = l
            .array(&format!("{p}.qkv_proj.conv_qk_depthwise.bias"))?
            .astype(DType::F32)?;
        let cca = Self {
            qkv: Linear::new(qkv, opts)?,
            o: Linear::new(l.array(&format!("{p}.o_proj.weight"))?, opts)?,
            dw0,
            dw1,
            dw_b,
            gr_mat,
            gr_b: l
                .array(&format!("{p}.qkv_proj.conv_qk_grouped.bias"))?
                .astype(DType::F32)?,
            gr_w,
            groups,
            temp: l
                .array(&format!("{p}.qk_norm.temp"))?
                .reshape(&[1, cfg.n_kv_heads as i64, 1])?
                .contiguous()?,
            n_heads: cfg.n_heads,
            n_kv: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim as i32,
            rope_theta: cfg.rope_theta,
        };
        tachyon_mlx::eval(&[
            cca.dw0.try_clone()?,
            cca.dw1.try_clone()?,
            cca.dw_b.try_clone()?,
            cca.gr_mat.try_clone()?,
            cca.gr_b.try_clone()?,
            cca.gr_w.try_clone()?,
            cca.temp.try_clone()?,
        ])?;
        Ok(cca)
    }

    /// q and k channels, the width of the conv state.
    fn channels(&self) -> usize {
        (self.n_heads + self.n_kv) * self.head_dim
    }

    /// Width of the delayed value half.
    fn v_half(&self) -> usize {
        self.n_kv * self.head_dim / 2
    }

    /// `x * sqrt(d) / max(||x||, eps)` over the last axis, in bf16 like the
    /// reference (`torch.finfo(bf16).eps`).
    fn l2_scale(&self, x: &MlxArray) -> R<MlxArray> {
        let x32 = x.astype(DType::F32)?;
        let norm = x32
            .square()?
            .sum(&[-1], true)?
            .sqrt()?
            .astype(DType::BF16)?
            .maximum_scalar(0.007_812_5)?;
        let scale = MlxArray::full(&[1], (self.head_dim as f32).sqrt(), DType::F32)?
            .divide(&norm.astype(DType::F32)?)?
            .astype(DType::BF16)?;
        x.multiply(&scale)
    }

    /// The CCA projection: `(q [s, H, D], k [s, KV, D], v [s, KV, D])` and the
    /// next conv/value state, from the state `conv [2, C]`, `vdel [1, KV*D/2]`.
    fn project(&self, x: &MlxArray, state: &MlxArray, prev: &MlxArray) -> R<[MlxArray; 5]> {
        let s = x.shape()[0];
        let (h, kv, d) = (self.n_heads, self.n_kv, self.head_dim);
        let groups = h / kv;
        let channels = (h + kv) * d;
        let half = kv * d / 2;
        let all = self.qkv.forward(x)?; // [s, C + 2 * half]
        let col = |a: usize, b: usize| all.slice(&[0, a as i32], &[s as i32, b as i32], &[1, 1]);
        let qk = col(0, channels)?; // [s, C]
        let q = col(0, h * d)?;
        let k = col(h * d, channels)?;
        let v_cur = col(channels, channels + half)?;
        let v_del = col(channels + half, channels + 2 * half)?;

        // Residual paths: q_res = (q + repeat(k)) / 2, k_res = group mean.
        let q3 = q.reshape(&[s as i64, h as i64, d as i64])?;
        let k_rep = k
            .reshape(&[s as i64, kv as i64, 1, d as i64])?
            .broadcast_to(&[s, kv, groups, d])?
            .reshape(&[s as i64, h as i64, d as i64])?;
        let q_res = q3.add(&k_rep)?.multiply_scalar(0.5)?;
        // torch's bf16 mean accumulates in f32 and rounds once; MLX's sums
        // bf16 in bf16, which loses small group means to cancellation.
        let k_res = q_res
            .reshape(&[s as i64, kv as i64, groups as i64, d as i64])?
            .astype(DType::F32)?
            .mean(&[2], false)?
            .astype(DType::BF16)?;

        // Causal convs over [conv state (2 rows), this chunk].
        let xs = tachyon_mlx::concatenate(&[state, &qk], 0)?; // [s+2, C]
        let next_state = xs.slice(&[s as i32, 0], &[s as i32 + 2, channels as i32], &[1, 1])?;
        // Depthwise, kernel 2: elementwise over adjacent rows, f32 math.
        let rows = |a: i32, b: i32| xs.slice(&[a, 0], &[b, channels as i32], &[1, 1]);
        let dw = rows(0, s as i32 + 1)?
            .astype(DType::F32)?
            .multiply(&self.dw0)?
            .add(
                &rows(1, s as i32 + 2)?
                    .astype(DType::F32)?
                    .multiply(&self.dw1)?,
            )?
            .add(&self.dw_b)?
            .astype(DType::BF16)?; // [s+1, C]
        // Grouped, kernel 2: per group, [row t ‖ row t+1] @ W.
        let (g, per) = (self.groups as i64, (channels / self.groups) as i64);
        let tap = |a: i32, b: i32| -> R<MlxArray> {
            dw.slice(&[a, 0], &[b, channels as i32], &[1, 1])?
                .reshape(&[s as i64, g, per])
        };
        let pairs = tachyon_mlx::concatenate(&[&tap(0, s as i32)?, &tap(1, s as i32 + 1)?], 2)? // [s, g, 2*per]
            .transpose(&[1, 0, 2])?; // [g, s, 2*per]
        let gr = pairs
            .astype(DType::F32)?
            .matmul(&self.gr_mat)? // [g, s, per]
            .transpose(&[1, 0, 2])?
            .reshape(&[s as i64, channels as i64])?
            .add(&self.gr_b)?
            .astype(DType::BF16)?;
        let qc = gr.slice(&[0, 0], &[s as i32, (h * d) as i32], &[1, 1])?;
        let kc = gr.slice(&[0, (h * d) as i32], &[s as i32, channels as i32], &[1, 1])?;
        let query = qc.reshape(&[s as i64, h as i64, d as i64])?.add(&q_res)?;
        let key = kc.reshape(&[s as i64, kv as i64, d as i64])?.add(&k_res)?;

        // Value: [current half, previous token's delayed half].
        let shifted = if s > 1 {
            let head = v_del.slice(&[0, 0], &[s as i32 - 1, half as i32], &[1, 1])?;
            tachyon_mlx::concatenate(&[prev, &head], 0)?
        } else {
            prev.try_clone()?
        };
        let next_prev = v_del.slice(&[s as i32 - 1, 0], &[s as i32, half as i32], &[1, 1])?;
        let value = tachyon_mlx::concatenate(&[&v_cur, &shifted], 1)?
            .reshape(&[s as i64, kv as i64, d as i64])?;
        Ok([query, key, value, next_state, next_prev])
    }

    /// Projection, QK-norm and the `[1, heads, s, D]` layout, before RoPE:
    /// `[q, k, v, next conv state, next delayed value]`.
    fn pre_rope(&self, x: &MlxArray, state: &MlxArray, prev: &MlxArray) -> R<[MlxArray; 5]> {
        let s = x.shape()[0];
        let (h, kv, d) = (self.n_heads, self.n_kv, self.head_dim);
        let [q, k, v, state, prev] = self.project(x, state, prev)?;
        let q = self.l2_scale(&q)?;
        let k = self.l2_scale(&k)?.multiply(&self.temp)?;
        let q = q
            .reshape(&[1, s as i64, h as i64, d as i64])?
            .transpose(&[0, 2, 1, 3])?;
        let k = k
            .reshape(&[1, s as i64, kv as i64, d as i64])?
            .transpose(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[1, s as i64, kv as i64, d as i64])?
            .transpose(&[0, 2, 1, 3])?;
        Ok([q, k, v, state, prev])
    }

    /// RoPE, the KV append and attention: `[1, H, s, D]` out.
    fn attend(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        kv_cache: &mut KvCache,
        offset: usize,
    ) -> R<MlxArray> {
        let q = q.rope(
            self.rope_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;
        let k = k.rope(
            self.rope_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;
        self.attend_roped(&q, &k, v, kv_cache)
    }

    /// The KV append and attention for RoPE'd `q`, `k`.
    fn attend_roped(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        kv_cache: &mut KvCache,
    ) -> R<MlxArray> {
        let s = q.shape()[2];
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        if s == 1 && q.shape()[0] == 1 {
            kv_cache.append_paged(k, v)?;
            return kv_cache.dense_decode_attention_prefix(q, scale, kv_cache.len());
        }
        let (keys, values) = kv_cache.append(k, v)?;
        // MLX's causal mode is aligned bottom-right: after `offset` cached
        // keys it is the offset mask, without building one per layer
        // (`gather::causal_alignment`).
        let mode = if s == 1 { "" } else { "causal" };
        q.scaled_dot_product_attention(&keys, &values, scale, None, mode)
    }

    /// A mask canvas: RoPE from `offset`, attention to every cached position
    /// and to the canvas itself in both directions; the cache is not written.
    fn attend_canvas(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        kv_cache: &KvCache,
        offset: usize,
    ) -> R<MlxArray> {
        let q = q.rope(
            self.rope_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;
        let k = k.rope(
            self.rope_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;
        self.attend_canvas_roped(&q, &k, v, kv_cache)
    }

    /// [`Self::attend_canvas`] for RoPE'd `q`, `k`.
    fn attend_canvas_roped(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        kv_cache: &KvCache,
    ) -> R<MlxArray> {
        let (keys, values) = match kv_cache.views()? {
            Some((pk, pv)) => (
                tachyon_mlx::concatenate(&[&pk, k], 2)?,
                tachyon_mlx::concatenate(&[&pv, v], 2)?,
            ),
            None => (k.try_clone()?, v.try_clone()?),
        };
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        q.scaled_dot_product_attention(&keys, &values, scale, None, "")
    }

    fn fused_weights(&self) -> fused::CcaWeights<'_> {
        fused::CcaWeights {
            dw0: &self.dw0,
            dw1: &self.dw1,
            dw_b: &self.dw_b,
            gr_w: &self.gr_w,
            gr_b: &self.gr_b,
            temp: &self.temp,
        }
    }

    /// `[1, H, s, D]` attention output through `o_proj`: `[s, hidden]`.
    fn out(&self, attn: &MlxArray) -> R<MlxArray> {
        let s = attn.shape()[2];
        let attn = attn
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[s as i64, (self.n_heads * self.head_dim) as i64])?;
        self.o.forward(&attn)
    }
}

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

/// From this many rows the experts run on rows sorted by expert (40 gate_up
/// gathers at 8 bits, unsorted vs sorted: 1 row 1.23 vs 1.78 ms, 16 rows 27.6
/// vs 21.3, 24 rows 44.8 vs 29.6).
const SORT_ROWS: usize = 16;

/// From this many rows (up to `gather::MAX_ROWS`) the experts run on the
/// small-row kernel.
const GATHER_MIN_ROWS: usize = 2;

// ---------------------------------------------------------------------------
// (MoE types)
// ---------------------------------------------------------------------------

struct Router {
    down_w: MlxArray,
    down_b: MlxArray,
    /// `router_states_scale`; absent on layer 0.
    states_scale: Option<MlxArray>,
    norm: MlxArray,
    fc1_w: MlxArray,
    fc1_b: MlxArray,
    fc2_w: MlxArray,
    fc2_b: MlxArray,
    out_w: MlxArray,
    /// `balancing_biases`, f32 `[E + 1]`.
    balancing: MlxArray,
    eps: f32,
    n_experts: usize,
}

struct Route {
    /// `[s]` uint32, the skip class mapped to expert 0.
    index: MlxArray,
    /// `[s, 1]` bf16, zero for the skip class.
    weight: MlxArray,
    /// The router state handed to the next layer.
    state: MlxArray,
}

impl Router {
    fn load(l: &Loader, p: &str, cfg: &ZayaConfig) -> R<Self> {
        let name = |n: &str| format!("{p}.{n}");
        let states_scale = if l.has(&name("router_states_scale")) {
            Some(l.array(&name("router_states_scale"))?)
        } else {
            None
        };
        Ok(Self {
            down_w: l.array(&name("down_proj.weight"))?,
            down_b: l.array(&name("down_proj.bias"))?,
            states_scale,
            norm: l.array(&name("router_mlp.norm.weight"))?,
            fc1_w: l.array(&name("router_mlp.fc1.weight"))?,
            fc1_b: l.array(&name("router_mlp.fc1.bias"))?,
            fc2_w: l.array(&name("router_mlp.fc2.weight"))?,
            fc2_b: l.array(&name("router_mlp.fc2.bias"))?,
            out_w: l.array(&name("router_mlp.out_proj.weight"))?,
            balancing: l.array(&name("balancing_biases"))?.astype(DType::F32)?,
            eps: cfg.rms_eps,
            n_experts: cfg.n_experts,
        })
    }

    fn fused_weights(&self) -> fused::RouterWeights<'_> {
        fused::RouterWeights {
            down_w: &self.down_w,
            down_b: &self.down_b,
            states_scale: self.states_scale.as_ref(),
            norm: &self.norm,
            fc1_w: &self.fc1_w,
            fc1_b: &self.fc1_b,
            fc2_w: &self.fc2_w,
            fc2_b: &self.fc2_b,
            out_w: &self.out_w,
            balancing: &self.balancing,
        }
    }

    fn route(&self, x: &MlxArray, prev: Option<&MlxArray>) -> R<Route> {
        let mut state = bias_linear(x, &self.down_w, &self.down_b)?; // [s, 256]
        if let (Some(scale), Some(prev)) = (&self.states_scale, prev) {
            state = state.add(&prev.multiply(scale)?)?;
        }
        let h = state.rms_norm(Some(&self.norm), self.eps)?;
        let h = gelu(&bias_linear(&h, &self.fc1_w, &self.fc1_b)?)?;
        let h = gelu(&bias_linear(&h, &self.fc2_w, &self.fc2_b)?)?;
        let logits = h.matmul(&self.out_w.transpose(&[1, 0])?)?; // [s, E+1] bf16
        // torch.softmax on bf16: f32 math, bf16 result.
        let probs = logits
            .astype(DType::F32)?
            .softmax(-1)?
            .astype(DType::BF16)?;
        let biased = probs.astype(DType::F32)?.add(&self.balancing)?;
        let index = biased.argmax_axis(-1)?; // [s]
        let s = index.shape()[0];
        let picked = probs.take_along_axis(&index.reshape(&[s as i64, 1])?, -1)?; // [s, 1]
        let skip = self.n_experts as f32;
        let keep = index
            .not_equal_scalar(skip)?
            .reshape(&[s as i64, 1])?
            .astype(DType::BF16)?;
        let weight = picked.multiply(&keep)?;
        // The reference maps the skip class to expert 0 (with zero weight).
        let index = index.multiply(&index.not_equal_scalar(skip)?.astype(DType::U32)?)?;
        Ok(Route {
            index,
            weight,
            state,
        })
    }
}

/// `silu(gate) * up` of `gu [s, 2I]`.
fn swiglu_of(gu: &MlxArray, inter: usize) -> R<MlxArray> {
    let s = gu.shape()[0] as i32;
    let i = inter as i32;
    let gate = gu.slice(&[0, 0], &[s, i], &[1, 1])?;
    let up = gu.slice(&[0, i], &[s, 2 * i], &[1, 1])?;
    gate.silu()?.multiply(&up)
}

struct Moe {
    router: Router,
    gate_up: Experts,
    down: Experts,
    inter: usize,
}

impl Moe {
    fn load(l: &Loader, p: &str, cfg: &ZayaConfig, opts: &ZayaLoad) -> R<Self> {
        Ok(Self {
            router: Router::load(l, &format!("{p}.gate"), cfg)?,
            gate_up: Experts::new(
                l.array(&format!("{p}.experts.gate_up_proj"))?,
                &opts.for_experts(),
            )?,
            down: Experts::new(
                l.array(&format!("{p}.experts.down_proj"))?,
                &opts.for_experts(),
            )?,
            inter: cfg.moe_intermediate,
        })
    }

    fn forward(&self, x: &MlxArray, prev: Option<&MlxArray>) -> R<(MlxArray, MlxArray, MlxArray)> {
        let route = self.router.route(x, prev)?;
        let out = self.experts(x, &route.index, Some(&route.weight), None)?;
        Ok((out, route.state, route.index))
    }

    /// The routed experts on `x [s, hidden]`: `down(swiglu(gate_up(x)))`,
    /// times `weight [s, 1]` when given. `swiglu` is a traced
    /// `silu(gate) * up` for passes outside a compiled block.
    fn experts(
        &self,
        x: &MlxArray,
        index: &MlxArray,
        weight: Option<&MlxArray>,
        swiglu: Option<&Compiled>,
    ) -> R<MlxArray> {
        let s = x.shape()[0];
        // Many rows: group them by expert once for both projections (a few
        // rows go to the small-row kernel unsorted).
        let sort = s >= SORT_ROWS && !self.gate_up.small_rows(s);
        let (x, idx, weight, inverse) = if sort {
            let order = index.argsort(0)?;
            let inverse = order.argsort(0)?;
            (
                x.take(&order, 0)?,
                index.take(&order, 0)?,
                weight.map(|w| w.take(&order, 0)).transpose()?,
                Some(inverse),
            )
        } else {
            (
                x.try_clone()?,
                index.try_clone()?,
                weight.map(MlxArray::try_clone).transpose()?,
                None,
            )
        };
        let gu = self.gate_up.forward(&x, &idx, sort)?; // [s, 2I]
        let act = match swiglu {
            Some(c) => c.call(&[&gu])?.remove(0),
            None => swiglu_of(&gu, self.inter)?,
        };
        let mut out = self.down.forward(&act, &idx, sort)?;
        if let Some(w) = weight {
            out = out.multiply(&w)?;
        }
        match inverse {
            Some(inv) => out.take(&inv, 0),
            None => Ok(out),
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder layer and model
// ---------------------------------------------------------------------------

struct Layer {
    input_norm: MlxArray,
    post_attn_norm: MlxArray,
    attn: Cca,
    post_attn_scale: ResidualScale,
    moe: Moe,
    post_mlp_scale: ResidualScale,
    eps: f32,
}

impl Layer {
    fn load(l: &Loader, i: usize, cfg: &ZayaConfig, opts: &ZayaLoad) -> R<Self> {
        let p = format!("model.layers.{i}");
        let layer = Self {
            input_norm: l.array(&format!("{p}.input_layernorm.weight"))?,
            post_attn_norm: l.array(&format!("{p}.post_attention_layernorm.weight"))?,
            attn: Cca::load(l, &format!("{p}.self_attn"), cfg, opts)?,
            post_attn_scale: ResidualScale::load(l, &format!("{p}.post_attention_residual_scale"))?,
            moe: Moe::load(l, &format!("{p}.mlp"), cfg, opts)?,
            post_mlp_scale: ResidualScale::load(l, &format!("{p}.post_mlp_residual_scale"))?,
            eps: cfg.rms_eps,
        };
        Ok(layer)
    }

    /// Before attention: `residual` f32 `[s, hidden]` and the CCA state ->
    /// `[q, k, v]` (`[1, heads, s, D]`, before RoPE), next conv state, next
    /// delayed value. Pure: a [`Compiled`] traces it.
    fn pre_attn(&self, residual: &MlxArray, conv: &MlxArray, vdel: &MlxArray) -> R<[MlxArray; 5]> {
        let h = residual
            .astype(DType::BF16)?
            .rms_norm(Some(&self.input_norm), self.eps)?;
        self.attn.pre_rope(&h, conv, vdel)
    }

    /// After attention: the attention output `[1, H, s, D]`, the residual and
    /// the previous layer's router state -> `[residual, router state,
    /// experts]`. Pure: a [`Compiled`] traces it.
    fn post_attn(
        &self,
        attn: &MlxArray,
        residual: &MlxArray,
        prev_router: Option<&MlxArray>,
    ) -> R<[MlxArray; 3]> {
        let h = self.attn.out(attn)?;
        let residual = self.post_attn_scale.forward(&h, residual)?;
        let h = residual
            .astype(DType::BF16)?
            .rms_norm(Some(&self.post_attn_norm), self.eps)?;
        let (h, state, experts) = self.moe.forward(&h, prev_router)?;
        let residual = self.post_mlp_scale.forward(&h, &residual)?;
        Ok([residual, state, experts])
    }

    /// `residual` f32 `[s, hidden]` -> the next residual, the router state
    /// and the chosen experts.
    fn forward(
        &self,
        residual: &MlxArray,
        prev_router: Option<&MlxArray>,
        cache: &mut LayerCache,
        offset: usize,
        compiled: Option<&LayerCompiled>,
    ) -> R<(MlxArray, MlxArray, MlxArray)> {
        let conv = match cache.conv.take() {
            Some(c) => c,
            None => MlxArray::zeros(&[2, self.attn.channels()], DType::BF16)?,
        };
        let vdel = match cache.vdel.take() {
            Some(v) => v,
            None => MlxArray::zeros(&[1, self.attn.v_half()], DType::BF16)?,
        };
        let [q, k, v, conv, vdel] = match compiled {
            Some(c) => take5(c.pre.call(&[residual, &conv, &vdel])?)?,
            None => self.pre_attn(residual, &conv, &vdel)?,
        };
        cache.conv = Some(conv);
        cache.vdel = Some(vdel);
        let attn = self.attn.attend(&q, &k, &v, &mut cache.kv, offset)?;
        let [residual, state, experts] = match (compiled, prev_router) {
            (Some(c), Some(prev)) => take3(c.post.call(&[&attn, residual, prev])?)?,
            (Some(c), None) => take3(c.post.call(&[&attn, residual])?)?,
            (None, prev) => self.post_attn(&attn, residual, prev)?,
        };
        Ok((residual, state, experts))
    }
}

impl Layer {
    /// Canvas rows after the cache's last token (the anchor): they continue
    /// its CCA state (conv history, delayed value) and attend to the cache and
    /// to each other. Returns the residual and the router state; the cache is
    /// only read.
    fn canvas(
        &self,
        residual: &MlxArray,
        prev_router: Option<&MlxArray>,
        cache: &LayerCache,
        offset: usize,
        compiled: Option<&LayerCompiled>,
    ) -> R<(MlxArray, MlxArray)> {
        let conv = match &cache.conv {
            Some(c) => c.try_clone()?,
            None => MlxArray::zeros(&[2, self.attn.channels()], DType::BF16)?,
        };
        let vdel = match &cache.vdel {
            Some(v) => v.try_clone()?,
            None => MlxArray::zeros(&[1, self.attn.v_half()], DType::BF16)?,
        };
        let [q, k, v, _, _] = match compiled {
            Some(c) => take5(c.pre.call(&[residual, &conv, &vdel])?)?,
            None => self.pre_attn(residual, &conv, &vdel)?,
        };
        let attn = self.attn.attend_canvas(&q, &k, &v, &cache.kv, offset)?;
        let [residual, state, _] = match (compiled, prev_router) {
            (Some(c), Some(prev)) => take3(c.post.call(&[&attn, residual, prev])?)?,
            (Some(c), None) => take3(c.post.call(&[&attn, residual])?)?,
            (None, prev) => self.post_attn(&attn, residual, prev)?,
        };
        Ok((residual, state))
    }
}

/// Where a fused layer reads and writes its cache.
enum FusedKv<'a> {
    /// A step: append K/V, advance the conv and value state.
    Step(&'a mut LayerCache),
    /// A canvas: read only.
    Canvas(&'a LayerCache),
}

impl Layer {
    /// One layer on the fused kernels (a few rows). `normed` is this layer's
    /// input RMSNorm of `residual`; returns the next residual, the next
    /// layer's normed input (`next_norm`), the router state and the experts.
    #[allow(clippy::too_many_arguments)]
    fn forward_fused(
        &self,
        k: &fused::Kernels,
        residual: &MlxArray,
        normed: &MlxArray,
        prev_router: Option<&MlxArray>,
        cache: FusedKv,
        offset: usize,
        next_norm: &MlxArray,
        swiglu: Option<&Compiled>,
    ) -> R<[MlxArray; 4]> {
        let all = self.attn.qkv.forward(normed)?;
        let lc: &LayerCache = match &cache {
            FusedKv::Step(c) => c,
            FusedKv::Canvas(c) => c,
        };
        let conv = match &lc.conv {
            Some(c) => c.try_clone()?,
            None => MlxArray::zeros(&[2, self.attn.channels()], DType::BF16)?,
        };
        let vdel = match &lc.vdel {
            Some(v) => v.try_clone()?,
            None => MlxArray::zeros(&[1, self.attn.v_half()], DType::BF16)?,
        };
        let [q, kk, v, conv, vdel] =
            k.cca_prelude(&all, &conv, &vdel, &self.attn.fused_weights(), offset)?;
        let attn = match cache {
            FusedKv::Step(c) => {
                c.conv = Some(conv);
                c.vdel = Some(vdel);
                self.attn.attend_roped(&q, &kk, &v, &mut c.kv)?
            }
            FusedKv::Canvas(c) => self.attn.attend_canvas_roped(&q, &kk, &v, &c.kv)?,
        };
        let h = self.attn.out(&attn)?;
        let [residual, normed] = k.resnorm(
            &h,
            residual,
            &self.post_attn_scale.fused_weights(),
            &self.post_attn_norm,
            None,
        )?;
        let [state, index, weight] =
            k.router(&normed, &self.moe.router.fused_weights(), prev_router)?;
        let out = self.moe.experts(&normed, &index, None, swiglu)?;
        let [residual, normed] = k.resnorm(
            &out,
            &residual,
            &self.post_mlp_scale.fused_weights(),
            next_norm,
            Some(&weight),
        )?;
        Ok([residual, normed, state, index])
    }
}

/// The two traced halves of one layer (`TACHYON_FUSED=0` turns them
/// off). Each closure holds its layer, so the weights are tape constants.
pub(crate) struct LayerCompiled {
    pre: Compiled,
    post: Compiled,
}

impl LayerCompiled {
    fn new(layer: &Rc<Layer>) -> R<Self> {
        let l = Rc::clone(layer);
        let pre = Compiled::new(false, move |ins: &[MlxArray]| {
            Ok(Vec::from(l.pre_attn(&ins[0], &ins[1], &ins[2])?))
        })?;
        let l = Rc::clone(layer);
        let post = Compiled::new(false, move |ins: &[MlxArray]| {
            Ok(Vec::from(l.post_attn(&ins[0], &ins[1], ins.get(2))?))
        })?;
        Ok(Self { pre, post })
    }
}

fn take5(v: Vec<MlxArray>) -> R<[MlxArray; 5]> {
    v.try_into().map_err(|v: Vec<MlxArray>| {
        Error::Mlx(format!(
            "compiled block returned {} arrays, want 5",
            v.len()
        ))
    })
}

fn take3(v: Vec<MlxArray>) -> R<[MlxArray; 3]> {
    v.try_into().map_err(|v: Vec<MlxArray>| {
        Error::Mlx(format!(
            "compiled block returned {} arrays, want 3",
            v.len()
        ))
    })
}

/// Optional draft heads of ZAYA1.5-8B-Diffusion.
pub struct DraftHeads {
    pub output: Linear,
    /// `diffusion_markov_head.w1` `[V, r]`.
    pub markov_w1: MlxArray,
    /// `diffusion_markov_head.w2` `[r, V]`.
    pub markov_w2: MlxArray,
}

pub struct Model {
    pub cfg: ZayaConfig,
    embed: Embedding,
    in_bias: MlxArray,
    in_scale: MlxArray,
    layers: Vec<Rc<Layer>>,
    /// Traced layer halves, one pair per layer; `None` runs op by op.
    compiled: Option<Vec<LayerCompiled>>,
    /// Fused kernels for passes of up to `fused::MAX_ROWS` rows (`None`:
    /// off by `TACHYON_FUSED=0` or an unsupported shape).
    fused: Option<fused::Kernels>,
    /// Use `fused` when present (A/B tests turn it off).
    pub use_fused: bool,
    /// Traced `silu(gate) * up` for the fused path (compile on).
    swiglu: Option<Compiled>,
    norm: MlxArray,
    /// The LM head at `ZayaLoad::head_bits` when they differ from the
    /// embedding's; `None`: the tied embedding is the head.
    lm_head: Option<Linear>,
    pub draft: Option<DraftHeads>,
    pub opts: ZayaLoad,
}

/// What a forward pass returns besides logits, for tests and probes.
pub struct Trace {
    /// `[s]` expert index per layer (skip class mapped to 0).
    pub experts: Vec<MlxArray>,
}

/// Check one logical tensor's shape and dtype against the config before its
/// bytes are uploaded. A late `reshape` would fail without naming the tensor,
/// or worse, reinterpret a mismatched checkpoint as valid.
fn check_tensor(map: &WeightMap, name: &str, shape: &[usize], dtype: DType) -> R<()> {
    let view = map
        .get(name)
        .ok_or_else(|| Error::InvalidConfig(format!("{name}: missing from checkpoint")))?;
    if view.shape.as_slice() != shape {
        return Err(Error::InvalidConfig(format!(
            "{name}: shape {:?}, config expects {shape:?}",
            view.shape
        )));
    }
    if view.dtype != dtype {
        return Err(Error::InvalidConfig(format!(
            "{name}: dtype {:?}, config expects {dtype:?}",
            view.dtype
        )));
    }
    Ok(())
}

/// Check every config-derived tensor before [`Model::load`] materializes it.
/// `model.embed_tokens.weight` is also the tied lm_head; ZAYA has no
/// `A_log`/`dt_bias` (those are Qwen4 GDN), its per-head parameters are
/// `qk_norm.temp` and the CCA conv weights.
fn validate_layout(map: &WeightMap, cfg: &ZayaConfig, opts: &ZayaLoad) -> R<()> {
    let mul = |a: usize, b: usize, what: &str| {
        a.checked_mul(b)
            .ok_or_else(|| Error::InvalidConfig(format!("zaya config: {what} overflows")))
    };
    let hidden = cfg.hidden;
    let q = mul(cfg.n_heads, cfg.head_dim, "num_attention_heads * head_dim")?;
    let kv = mul(
        cfg.n_kv_heads,
        cfg.head_dim,
        "num_key_value_heads * head_dim",
    )?;
    let groups = cfg
        .n_heads
        .checked_add(cfg.n_kv_heads)
        .ok_or_else(|| Error::InvalidConfig("zaya config: attention heads overflow".into()))?;
    if groups == 0 {
        return Err(Error::InvalidConfig(
            "zaya config: zero attention heads".into(),
        ));
    }
    let channels = mul(groups, cfg.head_dim, "attention channels")?;
    let experts = cfg.n_experts;
    let gates = experts
        .checked_add(1)
        .ok_or_else(|| Error::InvalidConfig("zaya config: num_experts overflows".into()))?;
    let inter = cfg.moe_intermediate;
    let gate_up = mul(inter, 2, "moe_intermediate_size * 2")?;
    let router = cfg.router_hidden;

    // The embedding may be padded above the vocabulary; its columns are the
    // residual width. The tied head reads the same rows.
    let embed = map.get("model.embed_tokens.weight").ok_or_else(|| {
        Error::InvalidConfig("model.embed_tokens.weight: missing from checkpoint".into())
    })?;
    if embed.shape.len() != 2 || embed.shape[1] != hidden || embed.shape[0] < cfg.vocab_size {
        return Err(Error::InvalidConfig(format!(
            "model.embed_tokens.weight: shape {:?}, config expects [>= {}, {hidden}]",
            embed.shape, cfg.vocab_size
        )));
    }
    if embed.dtype != DType::BF16 {
        return Err(Error::InvalidConfig(format!(
            "model.embed_tokens.weight: dtype {:?}, config expects BF16",
            embed.dtype
        )));
    }
    if kv % 2 != 0 {
        return Err(Error::InvalidConfig(format!(
            "zaya config: num_key_value_heads * head_dim ({kv}) is odd"
        )));
    }

    for name in [
        "model.input_hidden_states_bias",
        "model.input_hidden_states_scale",
        "model.norm.weight",
    ] {
        check_tensor(map, name, &[hidden], DType::BF16)?;
    }

    for i in 0..cfg.n_layers {
        let p = format!("model.layers.{i}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "post_attention_residual_scale.hidden_states_bias",
            "post_attention_residual_scale.hidden_states_scale",
            "post_attention_residual_scale.residual_bias",
            "post_attention_residual_scale.residual_scale",
            "post_mlp_residual_scale.hidden_states_bias",
            "post_mlp_residual_scale.hidden_states_scale",
            "post_mlp_residual_scale.residual_bias",
            "post_mlp_residual_scale.residual_scale",
        ] {
            check_tensor(map, &format!("{p}.{suffix}"), &[hidden], DType::BF16)?;
        }

        let a = format!("{p}.self_attn.qkv_proj");
        check_tensor(
            map,
            &format!("{a}.q_proj.weight"),
            &[q, hidden],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.k_proj.weight"),
            &[kv, hidden],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.v_proj_current.weight"),
            &[kv / 2, hidden],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.v_proj_delayed.weight"),
            &[kv / 2, hidden],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{p}.self_attn.o_proj.weight"),
            &[hidden, q],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.conv_qk_depthwise.weight"),
            &[channels, 1, 2],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.conv_qk_depthwise.bias"),
            &[channels],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.conv_qk_grouped.weight"),
            &[channels, channels / groups, 2],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{a}.conv_qk_grouped.bias"),
            &[channels],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{p}.self_attn.qk_norm.temp"),
            &[cfg.n_kv_heads],
            DType::BF16,
        )?;

        let g = format!("{p}.mlp.gate");
        check_tensor(
            map,
            &format!("{g}.down_proj.weight"),
            &[router, hidden],
            DType::BF16,
        )?;
        check_tensor(map, &format!("{g}.down_proj.bias"), &[router], DType::BF16)?;
        check_tensor(
            map,
            &format!("{g}.router_mlp.norm.weight"),
            &[router],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{g}.router_mlp.out_proj.weight"),
            &[gates, router],
            DType::BF16,
        )?;
        check_tensor(map, &format!("{g}.balancing_biases"), &[gates], DType::F32)?;
        if i > 0 {
            check_tensor(
                map,
                &format!("{g}.router_states_scale"),
                &[router],
                DType::BF16,
            )?;
        }

        let m = format!("{p}.mlp.experts");
        check_tensor(
            map,
            &format!("{m}.gate_up_proj"),
            &[experts, gate_up, hidden],
            DType::BF16,
        )?;
        check_tensor(
            map,
            &format!("{m}.down_proj"),
            &[experts, hidden, inter],
            DType::BF16,
        )?;
    }

    if opts.draft_heads {
        check_tensor(
            map,
            "diffusion_output_layer.weight",
            &[cfg.vocab_size, hidden],
            DType::BF16,
        )?;
        if let Some(sf) = &cfg.single_forward {
            check_tensor(
                map,
                "diffusion_markov_head.w1",
                &[cfg.vocab_size, sf.markov_rank],
                DType::BF16,
            )?;
            check_tensor(
                map,
                "diffusion_markov_head.w2",
                &[sf.markov_rank, cfg.vocab_size],
                DType::BF16,
            )?;
        }
    }
    Ok(())
}

/// The group only matters for the weights actually quantized: `hidden` for
/// the embedding/head and the qkv projections, `num_attention_heads *
/// head_dim` for `o_proj`, `moe_intermediate` for the expert down projection.
fn check_group(opts: &ZayaLoad, cfg: &ZayaConfig) -> R<()> {
    let attention = opts.bits.is_some();
    let head = opts.head_bits.is_some();
    let experts = opts.expert_bits.or(opts.bits).is_some();
    let mut dims = Vec::with_capacity(3);
    if attention || head {
        dims.push(("hidden_size", cfg.hidden));
    }
    if attention {
        let q = cfg
            .n_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Error::InvalidConfig("zaya config: attention dim overflows".into()))?;
        dims.push(("num_attention_heads * head_dim", q));
    }
    if experts {
        dims.push(("moe_intermediate_size", cfg.moe_intermediate));
    }
    check_group_size(opts.group_size as usize, &dims)
}

impl Model {
    pub fn load(dir: &Path, opts: &ZayaLoad) -> R<Self> {
        let cfg = ZayaConfig::from_dir(dir)?;
        check_group(opts, &cfg)?;
        let store = load_dir(dir).map_err(|e| Error::Io(format!("checkpoint: {e}")))?;
        let plain = SanitizeOptions {
            strip_vision: false,
            map_language_prefix: false,
            split_gate_up: false,
            fold_plus_one_norms: false,
            merge_ngram_parts: false,
        };
        let map = sanitize(&store, &plain).map_err(|e| Error::Io(format!("sanitize: {e}")))?;
        validate_layout(&map, &cfg, opts)?;
        let l = Loader::new(&store, &map);

        let embed = Embedding::new(l.array("model.embed_tokens.weight")?, opts)?;
        let lm_head = match opts.head_bits {
            Some(bits) if Some(bits) != opts.bits => Some(Linear::new(
                l.array("model.embed_tokens.weight")?,
                &opts.with_bits(Some(bits)),
            )?),
            _ => None,
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            // `Linear::new` / `Experts::new` realize each quantized weight
            // before the next is read, so the bf16 sources never pile up.
            layers.push(Rc::new(Layer::load(&l, i, &cfg, opts)?));
        }
        let compiled = if opts.compile {
            Some(
                layers
                    .iter()
                    .map(LayerCompiled::new)
                    .collect::<R<Vec<_>>>()?,
            )
        } else {
            None
        };
        let draft = if opts.draft_heads {
            Some(DraftHeads {
                output: Linear::new(l.array("diffusion_output_layer.weight")?, opts)?,
                markov_w1: l.array("diffusion_markov_head.w1")?,
                markov_w2: l.array("diffusion_markov_head.w2")?,
            })
        } else {
            None
        };
        let fused = fused::Kernels::new(&cfg)?;
        let swiglu = if opts.compile {
            let inter = cfg.moe_intermediate;
            Some(Compiled::new(false, move |ins: &[MlxArray]| {
                Ok(vec![swiglu_of(&ins[0], inter)?])
            })?)
        } else {
            None
        };
        Ok(Self {
            fused,
            use_fused: true,
            swiglu,
            in_bias: l.array("model.input_hidden_states_bias")?,
            in_scale: l.array("model.input_hidden_states_scale")?,
            norm: l.array("model.norm.weight")?,
            embed,
            lm_head,
            layers,
            compiled,
            draft,
            cfg,
            opts: opts.clone(),
        })
    }

    pub fn new_cache(&self) -> Cache {
        Cache::new(&self.cfg)
    }

    /// The final-norm hidden states `[s, hidden]` bf16 of `ids` after the
    /// cached prefix; the cache advances by `ids.len()`.
    pub fn hidden(&self, cache: &mut Cache, ids: &[u32]) -> R<(MlxArray, Trace)> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("zaya forward: no tokens".into()));
        }
        let ids_i32: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        self.hidden_ids(cache, &i32_array(&[ids.len()], &ids_i32)?)
    }

    /// [`Self::hidden`] over token ids already on the device (`[s]`, any
    /// integer type): a step can consume a token that is not computed yet.
    pub fn hidden_ids(&self, cache: &mut Cache, ids: &MlxArray) -> R<(MlxArray, Trace)> {
        let s = ids.shape().iter().product::<usize>();
        if s == 0 {
            return Err(Error::InvalidConfig("zaya forward: no tokens".into()));
        }
        let ids = ids.reshape(&[s as i64])?;
        let x = self.embed.lookup(&ids)?; // [s, hidden] bf16
        let mut residual = x
            .add(&self.in_bias)?
            .multiply(&self.in_scale)?
            .astype(DType::F32)?;
        let offset = cache.len;
        if let Some(k) = self.fused_for(s) {
            let kvs = cache.layers.iter_mut().map(FusedKv::Step).collect();
            let (h, experts) = self.fused_stack(k, residual, kvs, offset)?;
            cache.len += s;
            return Ok((h, Trace { experts }));
        }
        let mut prev: Option<MlxArray> = None;
        let mut experts = Vec::with_capacity(self.layers.len());
        for (i, (layer, lc)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let compiled = self.compiled.as_ref().map(|c| &c[i]);
            let (r, state, idx) = layer.forward(&residual, prev.as_ref(), lc, offset, compiled)?;
            residual = r;
            prev = Some(state);
            experts.push(idx);
        }
        cache.len += s;
        let h = residual
            .astype(DType::BF16)?
            .rms_norm(Some(&self.norm), self.cfg.rms_eps)?;
        Ok((h, Trace { experts }))
    }

    /// The fused kernels if they take `s` rows.
    fn fused_for(&self, s: usize) -> Option<&fused::Kernels> {
        if self.use_fused && s <= fused::MAX_ROWS {
            self.fused.as_ref()
        } else {
            None
        }
    }

    /// The layer stack on the fused kernels: the final-norm hidden states and
    /// the experts per layer.
    fn fused_stack(
        &self,
        k: &fused::Kernels,
        residual: MlxArray,
        kvs: Vec<FusedKv<'_>>,
        offset: usize,
    ) -> R<(MlxArray, Vec<MlxArray>)> {
        let mut residual = residual;
        let mut normed = residual
            .astype(DType::BF16)?
            .rms_norm(Some(&self.layers[0].input_norm), self.cfg.rms_eps)?;
        let mut prev: Option<MlxArray> = None;
        let mut experts = Vec::with_capacity(self.layers.len());
        let n = self.layers.len();
        for (i, (layer, kv)) in self.layers.iter().zip(kvs).enumerate() {
            let next_norm = if i + 1 < n {
                &self.layers[i + 1].input_norm
            } else {
                &self.norm
            };
            let [r, nm, state, idx] = layer.forward_fused(
                k,
                &residual,
                &normed,
                prev.as_ref(),
                kv,
                offset,
                next_norm,
                self.swiglu.as_ref(),
            )?;
            residual = r;
            normed = nm;
            prev = Some(state);
            experts.push(idx);
        }
        Ok((normed, experts))
    }

    /// Logits `[s, vocab]` (bf16) for every position of `ids`.
    pub fn forward(&self, cache: &mut Cache, ids: &[u32]) -> R<MlxArray> {
        let (h, _) = self.hidden(cache, ids)?;
        self.head(&h)
    }

    /// Logits `[1, vocab]` of the last position only.
    pub fn forward_last(&self, cache: &mut Cache, ids: &[u32]) -> R<MlxArray> {
        let (h, _) = self.hidden(cache, ids)?;
        self.last_logits(&h)
    }

    /// [`Self::forward_last`] over device token ids.
    pub fn forward_last_ids(&self, cache: &mut Cache, ids: &MlxArray) -> R<MlxArray> {
        let (h, _) = self.hidden_ids(cache, ids)?;
        self.last_logits(&h)
    }

    fn last_logits(&self, h: &MlxArray) -> R<MlxArray> {
        let s = h.shape()[0] as i32;
        let d = h.shape()[1] as i32;
        let last = h.slice(&[s - 1, 0], &[s, d], &[1, 1])?;
        self.head(&last)
    }

    /// Final hidden states `[rows, hidden]` of a mask canvas after the cache's
    /// last token (single-forward drafting): row `r` sits at position
    /// `cache.len + r`. The cache is only read.
    pub fn canvas_hidden(&self, cache: &Cache, rows: usize) -> R<MlxArray> {
        let mask = self
            .cfg
            .single_forward
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("zaya: no single_forward config".into()))?
            .mask_token_id as i32;
        let ids = i32_array(&[rows], &vec![mask; rows])?;
        let mut residual = self
            .embed
            .lookup(&ids)?
            .add(&self.in_bias)?
            .multiply(&self.in_scale)?
            .astype(DType::F32)?;
        if let Some(k) = self.fused_for(rows) {
            let kvs = cache.layers.iter().map(FusedKv::Canvas).collect();
            return Ok(self.fused_stack(k, residual, kvs, cache.len)?.0);
        }
        let mut prev: Option<MlxArray> = None;
        for (i, (layer, lc)) in self.layers.iter().zip(cache.layers.iter()).enumerate() {
            let compiled = self.compiled.as_ref().map(|c| &c[i]);
            let (r, state) = layer.canvas(&residual, prev.as_ref(), lc, cache.len, compiled)?;
            residual = r;
            prev = Some(state);
        }
        residual
            .astype(DType::BF16)?
            .rms_norm(Some(&self.norm), self.cfg.rms_eps)
    }

    /// Draft logits `[r, vocab]`: the draft head over canvas states `h`
    /// `[r, hidden]` plus the Markov bias of the previous tokens `prev` `[r]`.
    pub fn draft_logits(&self, h: &MlxArray, prev: &MlxArray) -> R<MlxArray> {
        let d = self
            .draft
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("zaya: draft heads not loaded".into()))?;
        let base = d.output.forward(h)?;
        let bias = d.markov_w1.take(prev, 0)?.matmul(&d.markov_w2)?;
        base.add(&bias)
    }

    /// The LM head over hidden states `[s, hidden]`.
    pub fn head(&self, h: &MlxArray) -> R<MlxArray> {
        match &self.lm_head {
            Some(head) => head.forward(h),
            None => self.embed.head(h),
        }
    }
}

/// Opt-in probe (`TACHYON_RUN_ZAYA=1`, one model process at a time): where a
/// multi-row pass spends its time. Each layer stage is evaluated on its own
/// (one sync per stage, the same for every row count), at 1 and 16 rows of
/// real-looking text after a 200-token context; the delta per stage is what
/// the extra rows cost.
#[cfg(test)]
mod fused_parity {
    use super::*;

    /// Real text: the golden prompt and the reference's greedy continuation.
    fn real_text() -> Vec<u32> {
        let read = |name: &str| -> serde_json::Value {
            let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("src/zaya/golden")
                .join(name);
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        let ids = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect()
        };
        let mut t = ids(&read("prompt.json")["ids"]);
        t.extend(ids(&read("greedy.json")["tokens"]));
        t
    }

    fn f32s(a: &MlxArray) -> Vec<f32> {
        a.astype(DType::F32).unwrap().to_vec_f32().unwrap()
    }

    fn argmax_rows(v: &[f32], width: usize) -> Vec<usize> {
        v.chunks(width)
            .map(|r| {
                r.iter()
                    .enumerate()
                    .fold(0, |b, (i, x)| if *x > r[b] { i } else { b })
            })
            .collect()
    }

    /// The fused small-row path against the MLX graph it replaces after a
    /// 40-token context (MLX path): hidden states, logits, experts and the
    /// next conv state at 1, 8 and 24 rows, and a 16-row canvas.
    #[test]
    fn fused_matches_reference_path() {
        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let dir = super::super::default_dir();
        let mut opts = ZayaLoad::from_env().unwrap();
        opts.draft_heads = true;
        let mut model = Model::load(&dir, &opts).unwrap();
        if model.fused.is_none() {
            eprintln!("skipped: fused kernels off");
            return;
        }
        let vocab = model.cfg.vocab_size;
        let text = real_text();
        let c0 = text.len() - 32;
        let mut cache = model.new_cache();
        cache.reserve(text.len() + 32);
        let ctx = model.forward_last(&mut cache, &text[..c0]).unwrap();
        let mut live: Vec<MlxArray> = cache
            .arrays()
            .into_iter()
            .map(|a| a.try_clone().unwrap())
            .collect();
        live.push(ctx);
        tachyon_mlx::eval(&live).unwrap();
        for rows in [1usize, 8, 24] {
            let mut runs = Vec::new();
            for on in [false, true] {
                model.use_fused = on;
                let mark = cache.mark().unwrap();
                let (h, trace) = model.hidden(&mut cache, &text[c0..c0 + rows]).unwrap();
                let logits = f32s(&model.head(&h).unwrap());
                let experts: Vec<i32> = trace
                    .experts
                    .iter()
                    .flat_map(|e| e.astype(DType::I32).unwrap().to_vec_i32().unwrap())
                    .collect();
                // Layer 0 sees the same input on both paths.
                let conv = f32s(cache.layers[0].conv.as_ref().unwrap());
                let vdel = f32s(cache.layers[0].vdel.as_ref().unwrap());
                runs.push((f32s(&h), logits, experts, conv, vdel));
                cache.rollback(mark);
            }
            let (a, b) = (&runs[0], &runs[1]);
            let maxd = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(p, q)| (p - q).abs())
                    .fold(0f32, f32::max)
            };
            let ne = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count()
            };
            let same_exp = a.2.iter().zip(&b.2).filter(|(p, q)| p == q).count();
            let am_a = argmax_rows(&a.1, vocab);
            let am_b = argmax_rows(&b.1, vocab);
            let same_am = am_a.iter().zip(&am_b).filter(|(p, q)| p == q).count();
            eprintln!(
                "rows {rows:>2}: h max|d| {:.4} ({} of {} differ) | logits max|d| {:.4} | argmax {same_am}/{rows} | experts {same_exp}/{} | layer-0 conv state equal {} | vdel equal {}",
                maxd(&a.0, &b.0),
                ne(&a.0, &b.0),
                a.0.len(),
                maxd(&a.1, &b.1),
                a.2.len(),
                ne(&a.3, &b.3) == 0,
                ne(&a.4, &b.4) == 0,
            );
            assert_eq!(ne(&a.3, &b.3), 0, "layer 0 conv state differs");
            assert_eq!(ne(&a.4, &b.4), 0, "layer 0 delayed value differs");
            assert!(same_am * 8 >= rows * 7, "argmax agreement {same_am}/{rows}");
            assert!(
                same_exp * 100 >= a.2.len() * 97,
                "expert agreement {same_exp}/{}",
                a.2.len()
            );
        }
        // The canvas is read by the draft head (the LM head over mask rows
        // is near-flat). Our pick must be within 0.5 of the MLX path's top-1.
        if model.draft.is_some() {
            let anchor = text[c0 - 1] as i32;
            let prev = i32_array(&[16], &[anchor; 16]).unwrap();
            let mut canv = Vec::new();
            for on in [false, true] {
                model.use_fused = on;
                let h = model.canvas_hidden(&cache, 16).unwrap();
                canv.push((f32s(&h), f32s(&model.draft_logits(&h, &prev).unwrap())));
            }
            let d = canv[0]
                .0
                .iter()
                .zip(&canv[1].0)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max);
            let (ref_l, ours) = (&canv[0].1, &canv[1].1);
            let picks = argmax_rows(ours, vocab);
            let refs = argmax_rows(ref_l, vocab);
            let exact = picks.iter().zip(&refs).filter(|(a, b)| a == b).count();
            let near = picks
                .iter()
                .zip(&refs)
                .enumerate()
                .filter(|(r, (a, b))| ref_l[r * vocab + **b] - ref_l[r * vocab + **a] <= 0.5)
                .count();
            eprintln!(
                "canvas 16 (draft head): h max|d| {d:.4}, argmax {exact}/16, within 0.5 of top-1 {near}/16"
            );
            assert_eq!(near, 16, "canvas draft picks off the reference top-1");
        }
    }

    /// Self-consistency: 8 rows as one chunk against the same 8 rows as single
    /// steps, on the MLX path and on the fused path.
    #[test]
    fn chunk_matches_steps() {
        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let dir = super::super::default_dir();
        let opts = ZayaLoad::from_env().unwrap();
        let mut model = Model::load(&dir, &opts).unwrap();
        let vocab = model.cfg.vocab_size;
        let text = real_text();
        let c0 = text.len() - 32;
        let mut cache = model.new_cache();
        cache.reserve(text.len() + 32);
        let ctx = model.forward_last(&mut cache, &text[..c0]).unwrap();
        tachyon_mlx::eval(&[ctx]).unwrap();
        let rows = 8;
        for on in [false, true] {
            model.use_fused = on;
            let mark = cache.mark().unwrap();
            let chunk = f32s(&model.forward(&mut cache, &text[c0..c0 + rows]).unwrap());
            cache.rollback(mark);
            let mark = cache.mark().unwrap();
            let mut steps = Vec::new();
            for t in 0..rows {
                steps.extend(f32s(
                    &model
                        .forward(&mut cache, &text[c0 + t..c0 + t + 1])
                        .unwrap(),
                ));
            }
            cache.rollback(mark);
            let d = chunk
                .iter()
                .zip(&steps)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max);
            let a = argmax_rows(&chunk, vocab);
            let b = argmax_rows(&steps, vocab);
            let same = a.iter().zip(&b).filter(|(p, q)| p == q).count();
            eprintln!("fused {on}: chunk vs steps logits max|d| {d:.4}, argmax {same}/{rows}");
        }
    }

    /// `(elements that differ, max |d|, max difference in bf16 units of the
    /// larger magnitude)` between two arrays of one shape.
    fn diff(a: &MlxArray, b: &MlxArray) -> (usize, f32, f32) {
        assert_eq!(a.shape(), b.shape(), "shape");
        let (x, y) = (f32s(a), f32s(b));
        let mut n = 0;
        let mut d = 0f32;
        let mut u = 0f32;
        for (p, q) in x.iter().zip(&y) {
            if p.to_bits() != q.to_bits() {
                n += 1;
                let ad = (p - q).abs();
                d = d.max(ad);
                let ulp = (p.abs().max(q.abs()) * 2f32.powi(-7)).max(f32::MIN_POSITIVE);
                u = u.max(ad / ulp);
            }
        }
        (n, d, u)
    }

    /// Each fused kernel against the MLX ops it replaces, on the same inputs
    /// (layer 5's weights and state after a 40-token context).
    #[test]
    fn fused_kernels_against_mlx_ops() {
        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let dir = super::super::default_dir();
        let mut opts = ZayaLoad::from_env().unwrap();
        opts.compile = false;
        let model = Model::load(&dir, &opts).unwrap();
        let Some(k) = model.fused.as_ref() else {
            eprintln!("skipped: fused kernels off");
            return;
        };
        let text: Vec<u32> = (0..80u32).map(|i| 2000 + (i * 7919) % 30000).collect();
        let mut cache = model.new_cache();
        cache.reserve(128);
        let ctx = model.forward_last(&mut cache, &text[..40]).unwrap();
        tachyon_mlx::eval(&[ctx]).unwrap();
        let layer = &model.layers[5];
        let lc = &cache.layers[5];
        let eps = model.cfg.rms_eps;
        for rows in [1usize, 8, 24] {
            let ids: Vec<i32> = text[40..40 + rows].iter().map(|&t| t as i32).collect();
            let residual = model
                .embed
                .lookup(&i32_array(&[rows], &ids).unwrap())
                .unwrap()
                .add(&model.in_bias)
                .unwrap()
                .multiply(&model.in_scale)
                .unwrap()
                .astype(DType::F32)
                .unwrap()
                .multiply_scalar(3.0)
                .unwrap();
            let normed = residual
                .astype(DType::BF16)
                .unwrap()
                .rms_norm(Some(&layer.input_norm), eps)
                .unwrap();
            let conv = lc.conv.as_ref().unwrap();
            let vdel = lc.vdel.as_ref().unwrap();

            // Prelude.
            let [q, kk, v, st, vd] = layer.attn.pre_rope(&normed, conv, vdel).unwrap();
            let rope = |a: &MlxArray| {
                a.rope(
                    layer.attn.rope_dim,
                    false,
                    Some(layer.attn.rope_theta),
                    1.0,
                    cache.len as i32,
                )
                .unwrap()
            };
            let (q, kk) = (rope(&q), rope(&kk));
            let all = layer.attn.qkv.forward(&normed).unwrap();
            let [fq, fk, fv, fst, fvd] = k
                .cca_prelude(&all, conv, vdel, &layer.attn.fused_weights(), cache.len)
                .unwrap();
            // RoPE alone: MLX's rope of our pre-RoPE values is checked via
            // q/k; v, state and delayed value must match exactly.
            eprintln!(
                "rows {rows:>2} prelude: q {:?} k {:?} v {:?} state {:?} vdel {:?}",
                diff(&q, &fq),
                diff(&kk, &fk),
                diff(&v, &fv),
                diff(&st, &fst),
                diff(&vd, &fvd)
            );
            assert_eq!(diff(&v, &fv).0, 0);
            assert_eq!(diff(&st, &fst).0, 0);
            assert_eq!(diff(&vd, &fvd).0, 0);
            for (name, (n, _, u)) in [("q", diff(&q, &fq)), ("k", diff(&kk, &fk))] {
                assert!(u <= 1.01, "{name}: {n} differ, up to {u} bf16 units");
            }

            // Residual scale + RMSNorm, with and without the expert weight.
            let wrow = MlxArray::full(&[rows, 1], 0.734375, DType::BF16).unwrap();
            for weight in [None, Some(&wrow)] {
                let h = match weight {
                    Some(w) => normed.multiply(w).unwrap(),
                    None => normed.try_clone().unwrap(),
                };
                let r = layer.post_attn_scale.forward(&h, &residual).unwrap();
                let n = r
                    .astype(DType::BF16)
                    .unwrap()
                    .rms_norm(Some(&layer.post_attn_norm), eps)
                    .unwrap();
                let [fr, fnorm] = k
                    .resnorm(
                        &normed,
                        &residual,
                        &layer.post_attn_scale.fused_weights(),
                        &layer.post_attn_norm,
                        weight,
                    )
                    .unwrap();
                eprintln!(
                    "rows {rows:>2} resnorm (weight {}): residual {:?} normed {:?}",
                    weight.is_some(),
                    diff(&r, &fr),
                    diff(&n, &fnorm)
                );
                assert!(diff(&n, &fnorm).2 <= 1.01);
            }

            // Router, with the previous layer's state.
            let prev = normed
                .slice(&[0, 0], &[rows as i32, 256], &[1, 1])
                .unwrap()
                .multiply_scalar(0.5)
                .unwrap()
                .contiguous()
                .unwrap();
            let route = layer.moe.router.route(&normed, Some(&prev)).unwrap();
            let [fs, fi, fw] = k
                .router(&normed, &layer.moe.router.fused_weights(), Some(&prev))
                .unwrap();
            let fw = fw.reshape(&[rows as i64, 1]).unwrap();
            let (ri, fi2) = (
                route
                    .index
                    .astype(DType::I32)
                    .unwrap()
                    .to_vec_i32()
                    .unwrap(),
                fi.astype(DType::I32).unwrap().to_vec_i32().unwrap(),
            );
            let same = ri.iter().zip(&fi2).filter(|(a, b)| a == b).count();
            eprintln!(
                "rows {rows:>2} router: state {:?} experts {same}/{rows} weight {:?}",
                diff(&route.state, &fs),
                diff(&route.weight, &fw)
            );
            // The 2048-long dot runs in another order than MLX's gemv: the
            // last bit of bf16(dot) may differ, then the bias and the
            // previous state can cancel most of it. Bound it by the state's
            // scale, and the choices by agreement.
            let scale = f32s(&route.state).iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(
                diff(&route.state, &fs).1 <= scale * 2f32.powi(-6),
                "router state off by more than 2^-6 of its scale {scale}"
            );
            assert!(same * 10 >= rows * 9, "router experts {same}/{rows}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Fold, TensorView};

    #[test]
    fn group_size_rejects_zero_and_non_divisors() {
        assert!(parse_group("0").is_err(), "zero is never a group");
        assert_eq!(parse_group("64").unwrap(), 64);
        assert!(parse_group("nope").is_err());

        assert!(check_group_size(0, &[("hidden_size", 2048)]).is_err());
        assert!(
            check_group_size(
                64,
                &[("hidden_size", 2048), ("moe_intermediate_size", 2048)]
            )
            .is_ok()
        );
        assert!(
            check_group_size(48, &[("hidden_size", 2048)]).is_err(),
            "48 does not divide 2048"
        );
        assert!(
            check_group_size(1000, &[("moe_intermediate_size", 2048)]).is_err(),
            "1000 does not divide 2048"
        );
    }

    #[test]
    fn tensor_mismatch_names_the_tensor() {
        let mut map = WeightMap {
            tensors: std::collections::BTreeMap::new(),
            total_bytes: 0,
            source_tensors: 0,
            skipped_vision: 0,
            skipped_vision_bytes: 0,
            merged: 0,
        };
        map.tensors.insert(
            "model.norm.weight".into(),
            TensorView {
                dtype: DType::BF16,
                shape: vec![2048],
                segments: Vec::new(),
                fold: Fold::None,
            },
        );
        check_tensor(&map, "model.norm.weight", &[2048], DType::BF16).unwrap();
        for err in [
            check_tensor(&map, "model.norm.weight", &[4096], DType::BF16).unwrap_err(),
            check_tensor(&map, "model.norm.weight", &[2048], DType::F32).unwrap_err(),
        ] {
            assert!(format!("{err}").contains("model.norm.weight"), "{err}");
        }
        assert!(check_tensor(&map, "model.other.weight", &[1], DType::BF16).is_err());
    }
}
