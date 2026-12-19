//! DFlash 2 block drafter for Qwen4 (`DFlash2DraftModel`, e.g.
//! `RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! The draft is a small dense decoder that proposes a whole block in one
//! forward. Its input rows are the target's token-table rows of
//! `[anchor, mask x (block - 1)]` at positions `n .. n + block`, where the
//! anchor is the last token the target emitted and `n` its position; its
//! keys and values are those rows' plus a context of every committed
//! position before `n`, made from target hidden states.
//!
//! Context: at every target id in `dflash_config.target_layer_ids` the target
//! records the input of the next layer's mixer, its hyper-connection streams
//! normalized, gated and averaged (`target_hidden_reduction` =
//! `next_layer_mix`, what SGLang's capture of a Qwen4 target records and
//! Splash reads). The concatenated rows go through `hidden_norm(fc(.))` once
//! and then through every draft layer's own `k_proj` / `k_norm` / RoPE and
//! `v_proj` into that layer's draft KV (5 layers x 2 heads x 128 x (K + V) x
//! bf16 = 5120 bytes a position).
//!
//! Block forward (the published DFlash draft architecture, laid out like the
//! draft checkpoints SGLang loads): pre-norm
//! layers whose attention and MLP sublayers are each wrapped in a dynamic
//! grouped depthwise convolution over the block rows (taps over the previous
//! rows of the block, per-row coefficients = `base_kernel` + a projection of
//! the normed input, one coefficient per group of `conv_group_size`
//! channels). Attention is causal inside the block when `is_causal` is true
//! (RadixArk's config) and every row sees the sliding window of context.
//!
//! Proposals (DFlash 2 selector): the draft's normed rows `1 ..` go through
//! the target's LM head; each slot keeps its top-k tokens and their logits;
//! a transition from candidate `p` of the previous slot (the anchor for the
//! first) to candidate `c` scores `logit[c] + <A[p] * W h, B[c]>` with the
//! predecessor / successor codebooks `A`, `B` and `W` the hidden projection.
//! Greedy decoding walks the argmax of each row from the first slot's best.
//!
//! The target verifies every proposal, so none of this changes what greedy
//! decoding emits; it only changes how many tokens a verification accepts.

use std::cell::{Cell, RefCell};
use std::path::Path;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use crate::load::{SanitizeOptions, load_dir, sanitize};

use super::dflash_plan::block_mask;
pub use super::dflash_plan::{
    DflashConfig, TargetDims, dp_path, expected_tensors, pick_confidence, walk_path,
};
use super::model::Model;
use super::ops::reshape;
use super::weights::{Loader, QuantLinear, i32_array};

type R<T> = Result<T, Error>;

// ---------------------------------------------------------------------------
// Target capture.

thread_local! {
    static AUX_ON: Cell<bool> = const { Cell::new(false) };
    static AUX: RefCell<Vec<(usize, Vec<MlxArray>)>> = const { RefCell::new(Vec::new()) };
}

/// Record `x`, the input of layer `layer`'s mixer, when a capture of that
/// layer is running on this thread.
pub(crate) fn put_aux(layer: usize, x: &MlxArray) {
    if !AUX_ON.with(Cell::get) {
        return;
    }
    AUX.with(|a| {
        if let Some((_, rows)) = a.borrow_mut().iter_mut().find(|(l, _)| *l == layer) {
            rows.push(x.clone());
        }
    });
}

struct AuxGuard;

impl Drop for AuxGuard {
    fn drop(&mut self) {
        AUX_ON.with(|c| c.set(false));
        AUX.with(|a| a.borrow_mut().clear());
    }
}

/// Run `f` (one or more target forwards over consecutive positions) and
/// return, with its result, the mixer inputs of `layers` for every position
/// it ran, `[1, S, layers.len() * d]` in the order of `layers`.
pub fn capture_aux<T>(layers: &[usize], f: impl FnOnce() -> R<T>) -> R<(T, MlxArray)> {
    if AUX_ON.with(Cell::get) {
        return Err(Error::InvalidConfig("nested target capture".into()));
    }
    AUX.with(|a| *a.borrow_mut() = layers.iter().map(|&l| (l, Vec::new())).collect());
    AUX_ON.with(|c| c.set(true));
    let guard = AuxGuard;
    let out = f()?;
    let parts = AUX.with(|a| std::mem::take(&mut *a.borrow_mut()));
    drop(guard);
    let mut per_layer = Vec::with_capacity(parts.len());
    for (layer, rows) in parts {
        if rows.is_empty() {
            return Err(Error::Mlx(format!("layer {layer} recorded no mixer input")));
        }
        let mut flat = Vec::with_capacity(rows.len());
        for row in &rows {
            let shape = row.shape();
            let d = *shape.last().unwrap_or(&0);
            let n: usize = shape.iter().product::<usize>() / d.max(1);
            flat.push(reshape(row, &[1, n, d])?);
        }
        let refs: Vec<&MlxArray> = flat.iter().collect();
        per_layer.push(if refs.len() == 1 {
            flat.remove(0)
        } else {
            tachyon_mlx::concatenate(&refs, 1)?
        });
    }
    let refs: Vec<&MlxArray> = per_layer.iter().collect();
    let aux = if refs.len() == 1 {
        per_layer.remove(0)
    } else {
        tachyon_mlx::concatenate(&refs, 2)?
    };
    Ok((out, aux))
}

// ---------------------------------------------------------------------------
// Weights.

/// A bf16 projection, or its affine copy ([`DflashLoad::bits`]).
enum Lin {
    /// `W.T` as a view: `x @ W.T`.
    Dense(MlxArray),
    Quant(QuantLinear),
}

impl Lin {
    fn load(l: &Loader, name: &str, bits: Option<i32>) -> R<Self> {
        let w = l.array(&format!("{name}.weight"))?;
        match bits {
            Some(bits) => {
                let (weight, scales, biases) = tachyon_mlx::quantize(&w, 64, bits, "affine")?;
                // Quantize now, one projection at a time: lazily, every bf16
                // source stays resident until the first proposal.
                let mut parts = vec![weight.clone(), scales.clone()];
                parts.extend(biases.clone());
                tachyon_mlx::eval(&parts)?;
                Ok(Self::Quant(QuantLinear {
                    weight,
                    scales,
                    biases,
                    group_size: 64,
                    bits,
                    mode: "affine".into(),
                }))
            }
            None => Ok(Self::Dense(w.transpose(&[1, 0])?)),
        }
    }

    fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        match self {
            Self::Dense(wt) => x.matmul(wt),
            Self::Quant(q) => q.forward(x),
        }
    }
}

/// `DFlashGroupedConv`: `base_kernel [2, taps, d]` (input side, output side)
/// plus `kernel_projection: d -> 2 * taps * groups`.
struct GroupedConv {
    base: MlxArray,
    proj: Lin,
    taps: usize,
    groups: usize,
    group: usize,
}

impl GroupedConv {
    fn load(l: &Loader, name: &str, cfg: &DflashConfig, bits: Option<i32>) -> R<Self> {
        Ok(Self {
            base: l.array(&format!("{name}.base_kernel"))?,
            proj: Lin::load(l, &format!("{name}.kernel_projection"), bits)?,
            taps: cfg.conv_taps,
            groups: cfg.hidden / cfg.conv_group,
            group: cfg.conv_group,
        })
    }

    /// Per-row coefficient deltas `[1, s, 2, taps, groups]` from the normed
    /// sublayer input.
    fn deltas(&self, x: &MlxArray, s: usize) -> R<MlxArray> {
        reshape(&self.proj.forward(x)?, &[1, s, 2, self.taps, self.groups])
    }

    /// `out[t] = sum_tap (base[side, tap] + delta[t, side, tap]) * h[t - tap]`,
    /// rows before the block's first reading zero. One kernel
    /// ([`CONV_SOURCE`]) for bf16 rows, with the ops' roundings; the ops
    /// otherwise.
    fn apply(&self, h: &MlxArray, deltas: &MlxArray, side: usize, s: usize) -> R<MlxArray> {
        if let Some(out) = self.apply_kernel(h, deltas, side, s)? {
            return Ok(out);
        }
        self.apply_ops(h, deltas, side, s)
    }

    fn apply_kernel(
        &self,
        h: &MlxArray,
        deltas: &MlxArray,
        side: usize,
        s: usize,
    ) -> R<Option<MlxArray>> {
        use tachyon_mlx::{MathMode, MetalOutput};
        let d = self.groups * self.group;
        let bf16 = |a: &MlxArray| a.dtype() == "bfloat16";
        if !tachyon_mlx::metal_available()
            || !(bf16(h) && bf16(deltas) && bf16(&self.base))
            || h.shape() != [1, s, d]
            || deltas.shape() != [1, s, 2, self.taps, self.groups]
            || self.base.shape() != [2, self.taps, d]
            || side > 1
            || s == 0
        {
            return Ok(None);
        }
        let params: Vec<u8> = [s, d, self.taps, self.groups, self.group, side]
            .iter()
            .flat_map(|&v| (v as i32).to_le_bytes())
            .collect();
        CONV.with(|cell| -> R<Option<MlxArray>> {
            if cell.get().is_none() {
                let source = format!("{}\n{CONV_SOURCE}", tachyon_mlx::METAL_PREAMBLE);
                let kernel = tachyon_mlx::fused_kernel(
                    CONV_LIBRARY,
                    &source,
                    "tq_draft_conv",
                    MathMode::Safe,
                )?;
                let _ = cell.set(kernel);
            }
            let kernel = cell.get().expect("set above");
            // The kernel reads row-contiguous arrays (no-ops for these).
            let (h, deltas, base) = (
                h.contiguous()?,
                deltas.contiguous()?,
                self.base.contiguous()?,
            );
            let out = kernel
                .launch(
                    &[&h, &deltas, &base],
                    &[MetalOutput {
                        shape: vec![1, s, d],
                        dtype: DType::BF16,
                    }],
                    &params,
                    [d as u32, s as u32, 1],
                    [d.min(256) as u32, 1, 1],
                )?
                .remove(0);
            Ok(Some(out))
        })
    }

    fn apply_ops(&self, h: &MlxArray, deltas: &MlxArray, side: usize, s: usize) -> R<MlxArray> {
        let d = self.groups * self.group;
        let (taps, groups) = (self.taps as i32, self.groups as i32);
        let delta = deltas.slice(
            &[0, 0, side as i32, 0, 0],
            &[1, s as i32, side as i32 + 1, taps, groups],
            &[1, 1, 1, 1, 1],
        )?;
        let delta = reshape(&delta, &[1, s, self.taps, self.groups, 1])?;
        let base = self.base.slice(
            &[side as i32, 0, 0],
            &[side as i32 + 1, taps, d as i32],
            &[1, 1, 1],
        )?;
        let base = reshape(&base, &[1, 1, self.taps, self.groups, self.group])?;
        let coef = reshape(&base.add(&delta)?, &[1, s, self.taps, d])?;
        let tap = |t: usize| -> R<MlxArray> {
            let c = coef.slice(
                &[0, 0, t as i32, 0],
                &[1, s as i32, t as i32 + 1, d as i32],
                &[1, 1, 1, 1],
            )?;
            reshape(&c, &[1, s, d])
        };
        let mut out = tap(0)?.multiply(h)?;
        for t in 1..self.taps {
            if t >= s {
                break;
            }
            let zeros = MlxArray::zeros(&[1, t, d], super::ops::dtype_of(h)?)?;
            let prev = h.slice(&[0, 0, 0], &[1, (s - t) as i32, d as i32], &[1, 1, 1])?;
            let shifted = tachyon_mlx::concatenate(&[&zeros, &prev], 1)?;
            out = out.add(&tap(t)?.multiply(&shifted)?)?;
        }
        Ok(out)
    }
}

struct DraftAttention {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: MlxArray,
    k_norm: MlxArray,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
}

impl DraftAttention {
    fn load(l: &Loader, name: &str, cfg: &DflashConfig, bits: Option<i32>) -> R<Self> {
        Ok(Self {
            q: Lin::load(l, &format!("{name}.q_proj"), bits)?,
            k: Lin::load(l, &format!("{name}.k_proj"), bits)?,
            v: Lin::load(l, &format!("{name}.v_proj"), bits)?,
            o: Lin::load(l, &format!("{name}.o_proj"), bits)?,
            q_norm: l.array(&format!("{name}.q_norm.weight"))?,
            k_norm: l.array(&format!("{name}.k_norm.weight"))?,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            eps: cfg.eps,
            theta: cfg.rope_theta,
        })
    }

    fn rope(&self, x: &MlxArray, pos: usize) -> R<MlxArray> {
        x.rope(
            self.head_dim as i32,
            false,
            Some(self.theta),
            1.0,
            pos as i32,
        )
    }

    /// Keys and values `[1, kv_heads, s, head_dim]` of rows `x` at `pos ..`.
    fn kv(&self, x: &MlxArray, s: usize, pos: usize) -> R<(MlxArray, MlxArray)> {
        let k = reshape(&self.k.forward(x)?, &[1, s, self.kv_heads, self.head_dim])?
            .rms_norm(Some(&self.k_norm), self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let v = reshape(&self.v.forward(x)?, &[1, s, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        Ok((self.rope(&k, pos)?, v))
    }

    fn forward(
        &self,
        x: &MlxArray,
        s: usize,
        pos: usize,
        ctx: Option<(&MlxArray, &MlxArray)>,
        mask: &MlxArray,
    ) -> R<MlxArray> {
        let q = reshape(&self.q.forward(x)?, &[1, s, self.heads, self.head_dim])?
            .rms_norm(Some(&self.q_norm), self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let q = self.rope(&q, pos)?;
        let (k, v) = self.kv(x, s, pos)?;
        let (keys, values) = match ctx {
            Some((ck, cv)) => (
                tachyon_mlx::concatenate(&[ck, &k], 2)?,
                tachyon_mlx::concatenate(&[cv, &v], 2)?,
            ),
            None => (k, v),
        };
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let out = q.scaled_dot_product_attention(&keys, &values, scale, Some(mask), "")?;
        let out = reshape(
            &out.transpose(&[0, 2, 1, 3])?,
            &[1, s, self.heads * self.head_dim],
        )?;
        self.o.forward(&out)
    }
}

struct DraftLayer {
    input_norm: MlxArray,
    post_norm: MlxArray,
    attn: DraftAttention,
    gate: Lin,
    up: Lin,
    down: Lin,
    attn_conv: GroupedConv,
    mlp_conv: GroupedConv,
    eps: f32,
}

impl DraftLayer {
    fn load(l: &Loader, index: usize, cfg: &DflashConfig, bits: Option<i32>) -> R<Self> {
        let name = format!("layers.{index}");
        Ok(Self {
            input_norm: l.array(&format!("{name}.input_layernorm.weight"))?,
            post_norm: l.array(&format!("{name}.post_attention_layernorm.weight"))?,
            attn: DraftAttention::load(l, &format!("{name}.self_attn"), cfg, bits)?,
            gate: Lin::load(l, &format!("{name}.mlp.gate_proj"), bits)?,
            up: Lin::load(l, &format!("{name}.mlp.up_proj"), bits)?,
            down: Lin::load(l, &format!("{name}.mlp.down_proj"), bits)?,
            attn_conv: GroupedConv::load(l, &format!("{name}.attention_conv"), cfg, bits)?,
            mlp_conv: GroupedConv::load(l, &format!("{name}.mlp_conv"), cfg, bits)?,
            eps: cfg.eps,
        })
    }

    /// `(mlp output, residual)` after this layer; the caller adds them.
    fn forward(
        &self,
        h: &MlxArray,
        residual: &MlxArray,
        s: usize,
        pos: usize,
        ctx: Option<(&MlxArray, &MlxArray)>,
        mask: &MlxArray,
    ) -> R<(MlxArray, MlxArray)> {
        let x = h.rms_norm(Some(&self.input_norm), self.eps)?;
        let ad = self.attn_conv.deltas(&x, s)?;
        let x = self.attn_conv.apply(&x, &ad, 0, s)?;
        let a = self.attn.forward(&x, s, pos, ctx, mask)?;
        let a = self.attn_conv.apply(&a, &ad, 1, s)?;
        let residual = a.add(residual)?;
        let x = residual.rms_norm(Some(&self.post_norm), self.eps)?;
        let md = self.mlp_conv.deltas(&x, s)?;
        let x = self.mlp_conv.apply(&x, &md, 0, s)?;
        let m = self.down.forward(
            &self
                .gate
                .forward(&x)?
                .silu()?
                .multiply(&self.up.forward(&x)?)?,
        )?;
        let m = self.mlp_conv.apply(&m, &md, 1, s)?;
        Ok((m, residual))
    }
}

struct Selector {
    predecessor: MlxArray,
    successor: MlxArray,
    proj: Lin,
}

/// The draft's context keys and values: every committed position from
/// `start` to `len - 1`, per draft layer `[1, kv_heads, len - start, head_dim]`.
///
/// A clone shares the arrays: they are never written in place (appends
/// concatenate, trims slice), so a clone kept aside stays as it was.
#[derive(Clone)]
pub struct DflashCache {
    keys: Vec<Option<MlxArray>>,
    values: Vec<Option<MlxArray>>,
    /// Committed positions the context covers (the next anchor's position).
    pub len: usize,
    /// The first position still held (older ones left the window).
    start: usize,
}

impl DflashCache {
    /// Live arrays of the draft context, for snapshot memory accounting.
    pub fn arrays(&self) -> Vec<&MlxArray> {
        self.keys
            .iter()
            .flatten()
            .chain(self.values.iter().flatten())
            .collect()
    }

    /// Forget everything from position `len` on. Only possible while the
    /// window still holds `len` (always, short of a 2048-token trim).
    pub fn truncate(&mut self, len: usize) -> R<()> {
        if len >= self.len {
            return Ok(());
        }
        if len < self.start {
            return Err(Error::InvalidConfig(format!(
                "draft context starts at {}, cannot keep {len}",
                self.start
            )));
        }
        let keep = (len - self.start) as i32;
        for slot in self.keys.iter_mut().chain(self.values.iter_mut()) {
            if let Some(a) = slot.take() {
                let s = a.shape();
                *slot = Some(a.slice(
                    &[0, 0, 0, 0],
                    &[s[0] as i32, s[1] as i32, keep, s[3] as i32],
                    &[1, 1, 1, 1],
                )?);
            }
        }
        self.len = len;
        Ok(())
    }
}

/// One block's proposals.
pub struct Proposal {
    /// The greedy path, `block - 1` tokens after the anchor.
    pub tokens: Vec<u32>,
    /// Candidate ids per slot, `[slots][top_k]`.
    pub candidates: Vec<Vec<u32>>,
    /// Transition scores `[slots][top_k (previous)][top_k]`; slot 0's rows
    /// are all the anchor's.
    pub scores: Vec<f32>,
    /// Per slot, the draft's probability of its pick: the softmax over the
    /// slot's top-k transition scores from the previous pick ([`pick_confidence`]).
    pub confidence: Vec<f32>,
}

fn check_tensors(cfg: &DflashConfig, vocab: usize, map: &crate::load::WeightMap) -> R<()> {
    let expected = expected_tensors(cfg, vocab);
    for (name, shape) in &expected {
        let view = map
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("DFlash draft: missing tensor {name}")))?;
        if view.shape != *shape {
            return Err(Error::InvalidConfig(format!(
                "DFlash draft: {name} is {:?}, expected {shape:?}",
                view.shape
            )));
        }
    }
    if map.len() != expected.len() {
        let known: std::collections::HashSet<&str> =
            expected.iter().map(|(n, _)| n.as_str()).collect();
        let extra: Vec<&String> = map
            .tensors
            .keys()
            .filter(|n| !known.contains(n.as_str()))
            .take(4)
            .collect();
        return Err(Error::InvalidConfig(format!(
            "DFlash draft: {} tensors, expected {} (unexpected: {extra:?})",
            map.len(),
            expected.len()
        )));
    }
    Ok(())
}

/// A loaded DFlash 2 draft.
pub struct Dflash {
    pub cfg: DflashConfig,
    fc: Lin,
    hidden_norm: MlxArray,
    layers: Vec<DraftLayer>,
    norm: MlxArray,
    selector: Selector,
    /// The mask token's input row `[1, 1, hidden]` in place of the target's
    /// token table row ([`DflashLoad::mask_row`]).
    mask_row: Option<MlxArray>,
}

/// How a draft is loaded: its weight precision and the mask token's row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DflashLoad {
    /// Quantize the projections to this many affine bits (groups of 64);
    /// `None` keeps bf16.
    pub bits: Option<i32>,
    /// A raw little-endian bf16 file of `hidden` values for the mask token.
    pub mask_row: Option<std::path::PathBuf>,
}

impl DflashLoad {
    /// `TACHYON_DFLASH_BITS`: 4 (the default) or 8 quantizes the
    /// projections to affine groups of 64 (Splash loads its drafts at 4
    /// bits), 16 keeps bf16. The draft only proposes, so its precision moves
    /// the acceptance and the round cost, never the output; `qwen4_dflash
    /// --cost` prints the draft's cost per round.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let bits = match get("TACHYON_DFLASH_BITS").map(|v| v.trim().to_string()) {
            Some(v) if v == "16" => None,
            Some(v) if v == "8" => Some(8),
            _ => Some(4),
        };
        Self {
            bits,
            mask_row: None,
        }
    }

    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }
}

impl Dflash {
    /// Load the draft in `dir` (`config.json` + `model.safetensors`) for
    /// `target` in bf16 with the table's mask row.
    pub fn load(dir: impl AsRef<Path>, target: impl Into<TargetDims>) -> R<Self> {
        Self::load_with(dir, target, &DflashLoad::default())
    }

    /// [`Self::load`] with explicit options.
    pub fn load_with(
        dir: impl AsRef<Path>,
        target: impl Into<TargetDims>,
        opts: &DflashLoad,
    ) -> R<Self> {
        let target = target.into();
        let dir = dir.as_ref();
        let cfg = DflashConfig::from_dir(dir, target)?;
        let bits = opts.bits;
        let mask_row = match &opts.mask_row {
            Some(path) => Some(read_mask_row(path, cfg.hidden)?),
            None => None,
        };
        let store = load_dir(dir).map_err(|e| Error::Io(format!("dflash: {e}")))?;
        let opts = SanitizeOptions {
            strip_vision: false,
            map_language_prefix: false,
            split_gate_up: false,
            fold_plus_one_norms: false,
            merge_ngram_parts: false,
        };
        let map =
            sanitize(&store, &opts).map_err(|e| Error::Io(format!("dflash sanitize: {e}")))?;
        check_tensors(&cfg, target.vocab, &map)?;
        let l = Loader::new(&store, &map);
        let fc = Lin::load(&l, "fc", bits)?;
        let layers = (0..cfg.layers)
            .map(|i| DraftLayer::load(&l, i, &cfg, bits))
            .collect::<R<Vec<_>>>()?;
        let selector = Selector {
            predecessor: l.array("candidate_selector.predecessor_codebook")?,
            successor: l.array("candidate_selector.successor_codebook")?,
            proj: Lin::load(&l, "candidate_selector.hidden_projection", bits)?,
        };
        let shape = selector.predecessor.shape();
        if shape != [target.vocab, cfg.selector_rank] {
            return Err(Error::InvalidConfig(format!(
                "DFlash selector codebook {shape:?}, expected [{}, {}]",
                target.vocab, cfg.selector_rank
            )));
        }
        Ok(Self {
            fc,
            hidden_norm: l.array("hidden_norm.weight")?,
            layers,
            norm: l.array("norm.weight")?,
            selector,
            mask_row,
            cfg,
        })
    }

    pub fn new_cache(&self) -> DflashCache {
        DflashCache {
            keys: (0..self.cfg.layers).map(|_| None).collect(),
            values: (0..self.cfg.layers).map(|_| None).collect(),
            len: 0,
            start: 0,
        }
    }

    /// An empty context that starts at position `pos`: the target cache
    /// already holds `0..pos` (a restored prefix snapshot) and the draft
    /// reads only what is appended from here.
    pub fn new_cache_at(&self, pos: usize) -> DflashCache {
        DflashCache {
            len: pos,
            start: pos,
            ..self.new_cache()
        }
    }

    /// Append committed positions `cache.len ..` from their captured target
    /// rows `[1, R, features]` ([`capture_aux`] over
    /// [`DflashConfig::capture_layers`]).
    pub fn append_context(&self, cache: &mut DflashCache, aux: &MlxArray) -> R<()> {
        let shape = aux.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Err(Error::Mlx(format!("draft context rows {shape:?}")));
        }
        let rows = shape[1];
        if rows == 0 {
            return Ok(());
        }
        let aux = aux.astype(DType::BF16)?;
        let c = self
            .fc
            .forward(&aux)?
            .rms_norm(Some(&self.hidden_norm), self.cfg.eps)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let (k, v) = layer.attn.kv(&c, rows, cache.len)?;
            let append = |slot: &mut Option<MlxArray>, new: MlxArray| -> R<()> {
                *slot = Some(match slot.take() {
                    Some(prev) => tachyon_mlx::concatenate(&[&prev, &new], 2)?,
                    None => new,
                });
                Ok(())
            };
            append(&mut cache.keys[index], k)?;
            append(&mut cache.values[index], v)?;
        }
        cache.len += rows;
        // Keep the positions the next block's first row still sees.
        if let Some(window) = self.cfg.window {
            let held = cache.len - cache.start;
            if held > window + 64 {
                let drop = held - window;
                for slot in cache.keys.iter_mut().chain(cache.values.iter_mut()) {
                    if let Some(a) = slot.take() {
                        let s = a.shape();
                        *slot = Some(
                            a.slice(
                                &[0, 0, drop as i32, 0],
                                &[s[0] as i32, s[1] as i32, s[2] as i32, s[3] as i32],
                                &[1, 1, 1, 1],
                            )?
                            .contiguous()?,
                        );
                    }
                }
                cache.start += drop;
            }
        }
        Ok(())
    }

    /// The attention mask `[1, 1, block, held + block]` for a block at
    /// `cache.len` ([`block_mask`]).
    fn mask(&self, cache: &DflashCache) -> R<MlxArray> {
        let s = self.cfg.block;
        let held = cache.len - cache.start;
        let m = block_mask(&self.cfg, cache.len, cache.start);
        MlxArray::from_bool(&[1, 1, s, held + s], &m)
    }

    /// The draft's normed rows `[1, block, d]` for a block whose input rows
    /// are `embeds` (`[1, block, d]`: the anchor's and the mask's token-table
    /// rows) at positions `cache.len ..`.
    pub fn block_hidden(&self, embeds: &MlxArray, cache: &DflashCache) -> R<MlxArray> {
        let s = self.cfg.block;
        let pos = cache.len;
        let h = embeds.astype(DType::BF16)?;
        let mask = self.mask(cache)?;
        let mut residual = h.try_clone()?;
        let mut x = h;
        for (index, layer) in self.layers.iter().enumerate() {
            let ctx = match (&cache.keys[index], &cache.values[index]) {
                (Some(k), Some(v)) => Some((k, v)),
                _ => None,
            };
            let (m, r) = layer.forward(&x, &residual, s, pos, ctx, &mask)?;
            residual = r;
            x = m.add(&residual)?;
            if index + 1 < self.layers.len() {
                residual = x.try_clone()?;
            }
        }
        x.rms_norm(Some(&self.norm), self.cfg.eps)
    }

    /// The input rows of a block: `[anchor, mask x (block - 1)]` through
    /// `embed` (the target's token table).
    pub fn block_ids(&self, anchor: u32) -> Vec<u32> {
        let mut ids = vec![self.cfg.mask_token; self.cfg.block];
        ids[0] = anchor;
        ids
    }

    /// Propose `block - 1` tokens after `anchor` (at position `cache.len`),
    /// with the target's token table (`embed`: ids -> `[1, n, d]`) and LM
    /// head (`head`: `[1, n, d]` -> logits `[1, n, vocab]`).
    pub fn propose_with(
        &self,
        embed: &dyn Fn(&[u32]) -> R<MlxArray>,
        head: &dyn Fn(&MlxArray) -> R<MlxArray>,
        cache: &DflashCache,
        anchor: u32,
    ) -> R<Proposal> {
        let s = self.cfg.block;
        let slots = s - 1;
        let k = self.cfg.top_k;
        let r = self.cfg.selector_rank;
        let embeds = match &self.mask_row {
            Some(row) => {
                let first = embed(&[anchor])?;
                let mut parts: Vec<&MlxArray> = vec![&first];
                parts.extend((1..s).map(|_| row));
                tachyon_mlx::concatenate(&parts, 1)?
            }
            None => embed(&self.block_ids(anchor))?,
        };
        let hidden = self.block_hidden(&embeds, cache)?;
        let d = self.cfg.hidden as i32;
        let rows = hidden.slice(&[0, 1, 0], &[1, s as i32, d], &[1, 1, 1])?;
        let mut logits = head(&rows)?.astype(DType::F32)?;
        if self.cfg.output_multiplier != 1.0 {
            logits = logits.multiply_scalar(self.cfg.output_multiplier)?;
        }
        let cand = top_k_rows(&logits, slots, k)?;
        let unary = logits.take_along_axis(&cand, -1)?;
        let proj = self.selector.proj.forward(&rows)?.astype(DType::F32)?;
        let anchor_ids = i32_array(&[1, 1, k], &vec![anchor as i32; k])?;
        let cand_i32 = cand.astype(DType::I32)?;
        let pred_ids = if slots > 1 {
            let prev = cand_i32.slice(&[0, 0, 0], &[1, slots as i32 - 1, k as i32], &[1, 1, 1])?;
            tachyon_mlx::concatenate(&[&anchor_ids, &prev], 1)?
        } else {
            anchor_ids
        };
        let gather = |table: &MlxArray, ids: &MlxArray| -> R<MlxArray> {
            let flat = reshape(ids, &[slots * k])?;
            reshape(&table.take(&flat, 0)?.astype(DType::F32)?, &[slots, k, r])
        };
        let a = gather(&self.selector.predecessor, &pred_ids)?;
        let b = gather(&self.selector.successor, &cand_i32)?;
        let a = a.multiply(&reshape(&proj, &[slots, 1, r])?)?;
        let scores = a
            .matmul(&b.transpose(&[0, 2, 1])?)?
            .add(&reshape(&unary, &[slots, 1, k])?)?;
        // One graph pass for both readbacks: reading `cand_i32` first would
        // wait for the head and top k, then again for the selector.
        let both = [cand_i32, scores];
        tachyon_mlx::eval(&both)?;
        let [cand_i32, scores] = both;
        let ids = cand_i32.to_vec_i32()?;
        let scores = scores.to_vec_f32()?;
        let candidates: Vec<Vec<u32>> = (0..slots)
            .map(|e| ids[e * k..(e + 1) * k].iter().map(|&v| v as u32).collect())
            .collect();
        let picks = walk_path(&scores, slots, k);
        let tokens = picks
            .iter()
            .enumerate()
            .map(|(e, &p)| candidates[e][p])
            .collect();
        let confidence = pick_confidence(&scores, &picks, slots, k);
        Ok(Proposal {
            tokens,
            candidates,
            scores,
            confidence,
        })
    }

    /// [`Self::propose_with`] over a [`Model`]'s token table and head.
    pub fn propose(&self, model: &Model, cache: &DflashCache, anchor: u32) -> R<Proposal> {
        let embed = |ids: &[u32]| -> R<MlxArray> {
            let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
            model.embed.forward(&i32_array(&[1, ids.len()], &host)?)
        };
        self.propose_with(&embed, &|h| model.head(h), cache, anchor)
    }
}

const TOP_K_LIBRARY: &str = "tachyon_dflash_top_k";

/// Two passes: threadgroup (chunk, row) takes the best `k` of its slice of
/// the row by `k` argmax rounds; then one threadgroup a row takes the best
/// `k` of the chunks' picks the same way. Ties go to the lower index, and the
/// picks come out best first.
const TOP_K_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TqTopK {
  int vocab;
  int k;
  int chunks;
};

constant constexpr int TQ_TOPK_THREADS = 1024;
constant constexpr int TQ_TOPK_PER = 8;

// The threadgroup's best (value, index) over every thread's `v[...]`; the
// winning thread clears its entry.
inline void tq_round(
    thread float* v,
    thread int* id,
    int n,
    threadgroup float* bv,
    threadgroup int* bi,
    uint lid,
    uint simd_gid,
    uint simd_lid,
    thread float& out_v,
    thread int& out_i) {
  float best = -INFINITY;
  int at = INT_MAX;
  int slot = -1;
  for (int j = 0; j < n; j++) {
    if (v[j] > best || (v[j] == best && id[j] < at)) {
      best = v[j];
      at = id[j];
      slot = j;
    }
  }
  for (ushort o = 16; o >= 1; o >>= 1) {
    const float ov = simd_shuffle_down(best, o);
    const int oi = simd_shuffle_down(at, o);
    if (ov > best || (ov == best && oi < at)) {
      best = ov;
      at = oi;
    }
  }
  if (simd_lid == 0) {
    bv[simd_gid] = best;
    bi[simd_gid] = at;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    best = bv[simd_lid];
    at = bi[simd_lid];
    for (ushort o = 16; o >= 1; o >>= 1) {
      const float ov = simd_shuffle_down(best, o);
      const int oi = simd_shuffle_down(at, o);
      if (ov > best || (ov == best && oi < at)) {
        best = ov;
        at = oi;
      }
    }
    if (simd_lid == 0) {
      bv[0] = best;
      bi[0] = at;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out_v = bv[0];
  out_i = bi[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = 0; j < n; j++) {
    if (id[j] == out_i) {
      v[j] = -INFINITY;
      id[j] = INT_MAX;
    }
  }
}

[[kernel]] void tq_topk_chunks(
    const device float* logits [[buffer(0)]],
    device float* cv [[buffer(1)]],
    device int* ci [[buffer(2)]],
    constant TqTopK& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup int bi[32];
  const int row = int(tid.y);
  const int span = (p.vocab + p.chunks - 1) / p.chunks;
  const int start = int(tid.x) * span;
  const int end = min(start + span, p.vocab);
  const device float* x = logits + size_t(row) * p.vocab;
  float v[TQ_TOPK_PER];
  int id[TQ_TOPK_PER];
  for (int j = 0; j < TQ_TOPK_PER; j++) {
    const int at = start + int(lid) + j * TQ_TOPK_THREADS;
    const bool ok = at < end;
    v[j] = ok ? x[at] : -INFINITY;
    id[j] = ok ? at : INT_MAX;
  }
  const size_t out = (size_t(row) * p.chunks + tid.x) * p.k;
  for (int r = 0; r < p.k; r++) {
    float bvv;
    int bii;
    tq_round(v, id, TQ_TOPK_PER, bv, bi, lid, simd_gid, simd_lid, bvv, bii);
    if (lid == 0) {
      cv[out + r] = bvv;
      ci[out + r] = bii;
    }
  }
}

[[kernel]] void tq_topk_merge(
    const device float* cv [[buffer(0)]],
    const device int* ci [[buffer(1)]],
    device uint32_t* picks [[buffer(2)]],
    constant TqTopK& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup int bi[32];
  const int row = int(tid.y);
  const int n = p.chunks * p.k;
  float v[1];
  int id[1];
  const bool ok = int(lid) < n;
  v[0] = ok ? cv[size_t(row) * n + lid] : -INFINITY;
  id[0] = ok ? ci[size_t(row) * n + lid] : INT_MAX;
  for (int r = 0; r < p.k; r++) {
    float bvv;
    int bii;
    tq_round(v, id, 1, bv, bi, lid, simd_gid, simd_lid, bvv, bii);
    if (lid == 0) {
      picks[size_t(row) * p.k + r] = uint32_t(bii);
    }
  }
}
"#;

thread_local! {
    static TOP_K: std::cell::OnceCell<(tachyon_mlx::FusedKernel, tachyon_mlx::FusedKernel)> =
        const { std::cell::OnceCell::new() };
    static CONV: std::cell::OnceCell<tachyon_mlx::FusedKernel> = const { std::cell::OnceCell::new() };
}

const CONV_LIBRARY: &str = "tachyon_dflash_conv";

/// [`GroupedConv::apply`] in one dispatch, one thread per output element
/// (grid `[d, rows]`): each product and sum rounds to bf16 as the separate
/// ops do (MLX computes a bf16 op in f32 and rounds the result), and taps
/// at or past the row count are skipped as the op loop skips them.
const CONV_SOURCE: &str = r#"
struct TqConv {
  int s;
  int d;
  int taps;
  int groups;
  int group;
  int side;
};

[[kernel]] void tq_draft_conv(
    const device bfloat16_t* h [[buffer(0)]],
    const device bfloat16_t* deltas [[buffer(1)]],
    const device bfloat16_t* base [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant TqConv& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  if (c >= p.d || t >= p.s) {
    return;
  }
  const int g = c / p.group;
  const int taps = min(p.taps, p.s);
  bfloat16_t acc = static_cast<bfloat16_t>(0.0f);
  for (int tap = 0; tap < taps; tap++) {
    const bfloat16_t coef = static_cast<bfloat16_t>(
        float(base[(p.side * p.taps + tap) * p.d + c]) +
        float(deltas[((t * 2 + p.side) * p.taps + tap) * p.groups + g]));
    const bfloat16_t hv = t >= tap ? h[(t - tap) * p.d + c] : static_cast<bfloat16_t>(0.0f);
    const bfloat16_t prod = static_cast<bfloat16_t>(float(coef) * float(hv));
    acc = tap == 0 ? prod : static_cast<bfloat16_t>(float(acc) + float(prod));
  }
  out[t * p.d + c] = acc;
}
"#;

/// The ids of the `k` largest of each of `rows` rows of f32 `logits`
/// `[1, rows, vocab]`, best first (ties to the lower id), as u32
/// `[1, rows, k]`; one dispatch pair instead of a sort of every row.
fn top_k_rows(logits: &MlxArray, rows: usize, k: usize) -> R<MlxArray> {
    use tachyon_mlx::{MathMode, MetalOutput};
    let vocab = *logits.shape().last().expect("logits have a vocab axis");
    // Chunks of at most 8 x 1024 entries; the merge holds every pick in one
    // threadgroup of 1024 threads.
    let chunks = vocab.div_ceil(8 * 1024);
    if k == 0 || k > 32 || chunks * k > 1024 {
        let order = logits
            .multiply_scalar(-1.0)?
            .argpartition(k as i32 - 1, -1)?;
        return order.slice(&[0, 0, 0], &[1, rows as i32, k as i32], &[1, 1, 1]);
    }
    let params: Vec<u8> = [vocab, k, chunks]
        .iter()
        .flat_map(|&v| (v as i32).to_le_bytes())
        .collect();
    TOP_K.with(|cell| -> R<MlxArray> {
        if cell.get().is_none() {
            let kernel = |name: &str| {
                tachyon_mlx::fused_kernel(TOP_K_LIBRARY, TOP_K_SOURCE, name, MathMode::Safe)
            };
            let _ = cell.set((kernel("tq_topk_chunks")?, kernel("tq_topk_merge")?));
        }
        let (chunk_kernel, merge_kernel) = cell.get().expect("set above");
        // The kernels read row-contiguous f32 (a no-op for the draft head's).
        let logits = logits.astype(DType::F32)?.contiguous()?;
        let mut part = chunk_kernel.launch(
            &[&logits],
            &[
                MetalOutput {
                    shape: vec![rows, chunks * k],
                    dtype: DType::F32,
                },
                MetalOutput {
                    shape: vec![rows, chunks * k],
                    dtype: DType::I32,
                },
            ],
            &params,
            [1024 * chunks as u32, rows as u32, 1],
            [1024, 1, 1],
        )?;
        let ci = part.remove(1);
        let cv = part.remove(0);
        let picks = merge_kernel
            .launch(
                &[&cv, &ci],
                &[MetalOutput {
                    shape: vec![1, rows, k],
                    dtype: DType::U32,
                }],
                &params,
                [1024, rows as u32, 1],
                [1024, 1, 1],
            )?
            .remove(0);
        Ok(picks)
    })
}

/// `hidden` raw little-endian bf16 values as a `[1, 1, hidden]` array.
fn read_mask_row(path: &Path, hidden: usize) -> R<MlxArray> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::Io(format!("dflash mask row {}: {e}", path.display())))?;
    if bytes.len() != hidden * 2 {
        return Err(Error::InvalidConfig(format!(
            "dflash mask row {} holds {} bytes, expected {} (bf16 x {hidden})",
            path.display(),
            bytes.len(),
            hidden * 2
        )));
    }
    MlxArray::from_bytes(&[1, 1, hidden], DType::BF16, &bytes)
}

#[cfg(test)]
mod tests {
    use super::super::dflash_plan::tests::{DIMS, DIR, draft_dir, rng};
    use super::*;

    /// The conv kernel gives the op chain's bits, both sides, every row
    /// count up to a block and past the tap count.
    #[test]
    fn conv_kernel_matches_ops() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (taps, group, d) = (2usize, 16usize, 2048usize);
        let groups = d / group;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut bf16 = |shape: &[usize], scale: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
                })
                .collect();
            MlxArray::from_f32(shape, &v)
                .unwrap()
                .astype(DType::BF16)
                .unwrap()
        };
        let base = bf16(&[2, taps, d], 1.5);
        let conv = GroupedConv {
            base: base.try_clone().unwrap(),
            proj: Lin::Dense(bf16(&[2 * taps * groups, d], 0.05)),
            taps,
            groups,
            group,
        };
        for s in [1usize, 2, 3, 8, 16] {
            let h = bf16(&[1, s, d], 3.0);
            let deltas = bf16(&[1, s, 2, taps, groups], 0.7);
            for side in 0..2 {
                let got = conv
                    .apply_kernel(&h, &deltas, side, s)
                    .unwrap()
                    .expect("bf16 rows take the kernel");
                let want = conv.apply_ops(&h, &deltas, side, s).unwrap();
                assert_eq!(got.shape(), want.shape());
                let bits = |a: &MlxArray| -> Vec<u32> {
                    a.astype(DType::F32)
                        .unwrap()
                        .to_vec_f32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                };
                let (g, w) = (bits(&got), bits(&want));
                let bad = g.iter().zip(&w).filter(|(a, b)| a != b).count();
                assert_eq!(bad, 0, "rows {s} side {side}: {bad} of {} differ", g.len());
            }
        }
    }

    /// The two-pass top-k gives the sorted top `k` (ties to the lower id) of
    /// rows with ties, a vocabulary that does not fill its last chunk and
    /// rows of equal values.
    #[test]
    fn top_k_rows_matches_a_sort() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        for (vocab, k) in [(248_320usize, 16usize), (1000, 16), (70_000, 8), (8192, 32)] {
            let rows = 7;
            let mut state = 0x9e37_79b9_u64 ^ vocab as u64;
            let mut values = Vec::with_capacity(rows * vocab);
            for r in 0..rows {
                for _ in 0..vocab {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    // Row 3 is constant; the others draw from 64 levels, so ties are common.
                    let v = if r == 3 {
                        1.5
                    } else {
                        ((state >> 40) % 64) as f32 / 8.0 - 4.0
                    };
                    values.push(v);
                }
            }
            let logits = MlxArray::from_f32(&[1, rows, vocab], &values).unwrap();
            let got = super::top_k_rows(&logits, rows, k)
                .unwrap()
                .to_vec_i32()
                .unwrap();
            for r in 0..rows {
                let row = &values[r * vocab..(r + 1) * vocab];
                let mut order: Vec<usize> = (0..vocab).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                let want: Vec<i32> = order[..k].iter().map(|&i| i as i32).collect();
                assert_eq!(
                    &got[r * k..(r + 1) * k],
                    &want[..],
                    "vocab {vocab} k {k} row {r}"
                );
            }
        }
    }

    #[test]
    fn grouped_conv_matches_reference() {
        let (taps, group, groups, s) = (2usize, 4usize, 3usize, 5usize);
        let d = group * groups;
        let mut r = rng(7);
        let base: Vec<f32> = (0..2 * taps * d).map(|_| r()).collect();
        let delta: Vec<f32> = (0..s * 2 * taps * groups).map(|_| r()).collect();
        let h: Vec<f32> = (0..s * d).map(|_| r()).collect();
        let conv = GroupedConv {
            base: MlxArray::from_f32(&[2, taps, d], &base).unwrap(),
            proj: Lin::Dense(MlxArray::zeros(&[d, 2 * taps * groups], DType::F32).unwrap()),
            taps,
            groups,
            group,
        };
        let deltas = MlxArray::from_f32(&[1, s, 2, taps, groups], &delta).unwrap();
        let x = MlxArray::from_f32(&[1, s, d], &h).unwrap();
        for side in 0..2 {
            let got = conv
                .apply(&x, &deltas, side, s)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            for t in 0..s {
                for c in 0..d {
                    let mut want = 0f32;
                    for j in 0..taps.min(t + 1) {
                        let coef = base[(side * taps + j) * d + c]
                            + delta[((t * 2 + side) * taps + j) * groups + c / group];
                        want += coef * h[(t - j) * d + c];
                    }
                    assert!(
                        (got[t * d + c] - want).abs() < 1e-5,
                        "side {side} t {t} c {c}"
                    );
                }
            }
        }
    }

    /// A target stand-in: token rows from a hash of the id, and a head that
    /// scores 4096 columns and nothing else.
    fn toy_embed(ids: &[u32]) -> R<MlxArray> {
        let d = 2048;
        let mut rows = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let mut r = rng(id as u64 + 11);
            rows.extend((0..d).map(|_| r() * 0.5));
        }
        MlxArray::from_f32(&[1, ids.len(), d], &rows)
    }

    fn toy_head(w: &MlxArray) -> impl Fn(&MlxArray) -> R<MlxArray> + '_ {
        move |h| {
            let small = h.astype(DType::F32)?.matmul(w)?;
            let pad = MlxArray::full(&[1, h.shape()[1], 248320 - 4096], -1e4, DType::F32)?;
            tachyon_mlx::concatenate(&[&small, &pad], 2)
        }
    }

    fn captures(rows: usize, seed: u64) -> R<MlxArray> {
        let mut r = rng(seed);
        let v: Vec<f32> = (0..rows * 5 * 2048).map(|_| r()).collect();
        MlxArray::from_f32(&[1, rows, 5 * 2048], &v)
    }

    #[test]
    fn real_draft_forward_is_finite_deterministic_and_causal() {
        let _alloc = crate::qwen4::cache::tests::alloc_guard();
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                tachyon_mlx::memory_clear_cache();
            }
        }
        let _clear = Clear;
        let Some(dir) = draft_dir() else {
            eprintln!("skipped: no draft in ~/{DIR}");
            return;
        };
        let draft = Dflash::load(&dir, DIMS).unwrap();
        let mut r = rng(99);
        let w: Vec<f32> = (0..2048 * 4096).map(|_| r() * 0.02).collect();
        let w = MlxArray::from_f32(&[2048, 4096], &w).unwrap();
        let head = toy_head(&w);

        let aux = captures(40, 5).unwrap();
        let mut whole = draft.new_cache();
        draft.append_context(&mut whole, &aux).unwrap();
        assert_eq!(whole.len, 40);
        // The same rows in two pieces give the same context.
        let mut parts = draft.new_cache();
        let cut = |a: usize, b: usize| {
            aux.slice(&[0, a as i32, 0], &[1, b as i32, 5 * 2048], &[1, 1, 1])
                .unwrap()
        };
        draft.append_context(&mut parts, &cut(0, 25)).unwrap();
        draft.append_context(&mut parts, &cut(25, 40)).unwrap();
        let ids = draft.block_ids(1234);
        let embeds = toy_embed(&ids).unwrap();
        let a = draft
            .block_hidden(&embeds, &whole)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let b = draft
            .block_hidden(&embeds, &parts)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let again = draft
            .block_hidden(&embeds, &whole)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(a.len(), 8 * 2048);
        assert!(a.iter().all(|v| v.is_finite()), "non-finite draft rows");
        assert!(a.iter().any(|v| v.abs() > 1e-3));
        assert_eq!(a, again, "two runs differ");
        // bf16 matmuls of different row counts round differently.
        let rel = |x: &[f32], y: &[f32]| {
            let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max)
                / top
        };
        let split = rel(&a, &b);
        eprintln!("chunked context: relative difference {split}");
        assert!(split < 0.05, "chunked context differs by {split}");

        // Causality inside the block: rows 0..=4 do not read row 5.
        let mut other = ids.clone();
        other[5] = 77;
        let moved = draft
            .block_hidden(&toy_embed(&other).unwrap(), &whole)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(
            &a[..5 * 2048],
            &moved[..5 * 2048],
            "an earlier row read a later one"
        );
        assert_ne!(&a[5 * 2048..6 * 2048], &moved[5 * 2048..6 * 2048]);

        // A different context changes the block.
        let mut other_ctx = draft.new_cache();
        draft
            .append_context(&mut other_ctx, &captures(40, 6).unwrap())
            .unwrap();
        let c = draft
            .block_hidden(&embeds, &other_ctx)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_ne!(a, c);

        // Truncating the context and appending the same rows again.
        let mut cache = draft.new_cache();
        draft.append_context(&mut cache, &aux).unwrap();
        cache.truncate(30).unwrap();
        draft.append_context(&mut cache, &cut(30, 40)).unwrap();
        let t = draft
            .block_hidden(&embeds, &cache)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let split = rel(&a, &t);
        assert!(
            split < 0.05,
            "truncate + re-append changed the context by {split}"
        );

        let embed = |ids: &[u32]| toy_embed(ids);
        let p1 = draft.propose_with(&embed, &head, &whole, 1234).unwrap();
        let p2 = draft.propose_with(&embed, &head, &whole, 1234).unwrap();
        assert_eq!(p1.tokens, p2.tokens);
        assert_eq!(p1.tokens.len(), 7);
        assert!(p1.tokens.iter().all(|&t| (t as usize) < 4096));
        assert!(p1.scores.iter().all(|v| v.is_finite()));
        for slot in &p1.candidates {
            let mut u = slot.clone();
            u.sort_unstable();
            u.dedup();
            assert_eq!(u.len(), 16, "candidates repeat");
        }
        assert_eq!(
            p1.tokens,
            walk_path(&p1.scores, 7, 16)
                .iter()
                .enumerate()
                .map(|(e, &p)| p1.candidates[e][p])
                .collect::<Vec<_>>()
        );
    }
}
