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

use serde::Deserialize;
use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use crate::load::{SanitizeOptions, load_dir, sanitize};

use super::config::Qwen4Config;
use super::model::Model;
use super::ops::reshape;
use super::weights::{Loader, QuantLinear, i32_array};

type R<T> = Result<T, Error>;

#[derive(Deserialize)]
struct RawConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    use_sliding_window: Option<bool>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    use_gemma_norm: Option<bool>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    rope_is_neox_style: Option<bool>,
    #[serde(default)]
    has_embed_tokens: Option<bool>,
    dflash_config: RawDflash,
}

#[derive(Deserialize)]
struct RawDflash {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
    #[serde(default)]
    output_multiplier: Option<f64>,
    #[serde(default)]
    final_logit_softcapping: Option<f64>,
    #[serde(default)]
    attention_sink_bias: Option<bool>,
    #[serde(default)]
    attention_value_scale: Option<f64>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    target_hidden_reduction: Option<String>,
    #[serde(default)]
    num_target_layers: Option<usize>,
}

/// The draft's shape, read from its `config.json` and checked against the
/// target.
#[derive(Clone, Debug)]
pub struct DflashConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    /// Rows a block drafts, the anchor included.
    pub block: usize,
    /// Target layer ids whose rows the context reads (each read at the next
    /// layer's mixer input).
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
    pub causal: bool,
    /// Sliding window of every layer; `None` attends to the whole context.
    pub window: Option<usize>,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub top_k: usize,
    pub output_multiplier: f32,
}

/// What the draft checks against its target.
#[derive(Clone, Copy, Debug)]
pub struct TargetDims {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
}

impl From<&Qwen4Config> for TargetDims {
    fn from(c: &Qwen4Config) -> Self {
        Self {
            hidden: c.hidden,
            vocab: c.vocab,
            layers: c.n_layers,
        }
    }
}

impl DflashConfig {
    pub fn from_dir(dir: &Path, target: impl Into<TargetDims>) -> R<Self> {
        let target = target.into();
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let raw: RawConfig = serde_json::from_str(&text)
            .map_err(|e| Error::InvalidConfig(format!("{}: {e}", path.display())))?;
        let d = &raw.dflash_config;
        let refuse = |what: &str| Err(Error::InvalidConfig(format!("DFlash draft: {what}")));
        if raw.hidden_size != target.hidden {
            return refuse(&format!(
                "hidden {} differs from the target's {}",
                raw.hidden_size, target.hidden
            ));
        }
        if raw.vocab_size != target.vocab {
            return refuse(&format!(
                "vocabulary {} differs from the target's {}",
                raw.vocab_size, target.vocab
            ));
        }
        if raw.has_embed_tokens == Some(true) {
            return refuse("a draft with its own token table is not supported");
        }
        if raw.use_gemma_norm == Some(true) || raw.attention_bias == Some(true) {
            return refuse("gemma norms and attention biases are not supported");
        }
        if raw.rope_is_neox_style == Some(false) || raw.partial_rotary_factor.is_some_and(|f| f != 1.0)
        {
            return refuse("only full neox RoPE is supported");
        }
        if raw.hidden_act.as_deref().is_some_and(|a| a != "silu") {
            return refuse("only the silu MLP is supported");
        }
        if d.final_logit_softcapping.is_some()
            || d.attention_sink_bias == Some(true)
            || d.attention_value_scale.is_some()
            || d.projector_type.is_some()
        {
            return refuse("softcap, attention sinks, value scale and projectors are not supported");
        }
        if d.target_hidden_reduction
            .as_deref()
            .is_some_and(|r| r != "next_layer_mix")
        {
            return refuse(&format!(
                "target_hidden_reduction {:?}: a Qwen4 target gives next_layer_mix",
                d.target_hidden_reduction
            ));
        }
        if d.num_target_layers.is_some_and(|n| n != target.layers) {
            return refuse("num_target_layers differs from the target");
        }
        if d.target_layer_ids.is_empty()
            || d.target_layer_ids.iter().any(|&id| id + 1 >= target.layers)
        {
            return refuse("every target layer id needs a next layer to read");
        }
        if d.mask_token_id as usize >= target.vocab {
            return refuse("mask token outside the vocabulary");
        }
        let (Some(rank), Some(top_k)) = (d.selector_rank, d.selector_top_k) else {
            return refuse("no candidate selector (selector_rank, selector_top_k)");
        };
        let taps = d.conv_kernel_size.unwrap_or(0);
        let group = d.conv_group_size.unwrap_or(16);
        if taps == 0 || raw.hidden_size % group != 0 {
            return refuse("the grouped convolution needs taps and a group dividing hidden");
        }
        if d.block_size < 2 {
            return refuse("a block needs the anchor and one proposal");
        }
        let sliding = raw.use_sliding_window.unwrap_or(false)
            && raw
                .layer_types
                .as_ref()
                .is_none_or(|t| t.iter().all(|l| l == "sliding_attention"));
        Ok(Self {
            hidden: raw.hidden_size,
            intermediate: raw.intermediate_size,
            layers: raw.num_hidden_layers,
            heads: raw.num_attention_heads,
            kv_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta as f32,
            block: d.block_size,
            target_layers: d.target_layer_ids.clone(),
            mask_token: d.mask_token_id,
            causal: raw.is_causal.unwrap_or(false),
            window: if sliding { raw.sliding_window } else { None },
            conv_taps: taps,
            conv_group: group,
            selector_rank: rank,
            top_k,
            output_multiplier: d.output_multiplier.unwrap_or(1.0) as f32,
        })
    }

    /// The target layers whose mixer input the context reads: each id + 1.
    pub fn capture_layers(&self) -> Vec<usize> {
        self.target_layers.iter().map(|&id| id + 1).collect()
    }
}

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

/// A bf16 projection, or its 4-bit affine copy (`TACHYON_DFLASH_BITS=4`).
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
    /// rows before the block's first reading zero.
    fn apply(&self, h: &MlxArray, deltas: &MlxArray, side: usize, s: usize) -> R<MlxArray> {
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
        x.rope(self.head_dim as i32, false, Some(self.theta), 1.0, pos as i32)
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
        let m = self
            .down
            .forward(&self.gate.forward(&x)?.silu()?.multiply(&self.up.forward(&x)?)?)?;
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
pub struct DflashCache {
    keys: Vec<Option<MlxArray>>,
    values: Vec<Option<MlxArray>>,
    /// Committed positions the context covers (the next anchor's position).
    pub len: usize,
    /// The first position still held (older ones left the window).
    start: usize,
}

impl DflashCache {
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

/// Which keys each block row sees, row-major `[block][held + block]`: the
/// context positions `start .. len` then the block `len .. len + block`.
/// Context is causal by position, the block causal when `cfg.causal` (else
/// every block row sees the whole block), all of it inside the sliding
/// window (`q - k < window`).
fn block_mask(cfg: &DflashConfig, len: usize, start: usize) -> Vec<bool> {
    let s = cfg.block;
    let held = len - start;
    let total = held + s;
    let mut m = Vec::with_capacity(s * total);
    for i in 0..s {
        let q = len + i;
        for j in 0..total {
            let k = if j < held { start + j } else { len + (j - held) };
            let visible = if j < held || cfg.causal { k <= q } else { true };
            let in_window = cfg.window.is_none_or(|w| q < k + w);
            m.push(visible && in_window);
        }
    }
    m
}

/// Every tensor the draft reads, with its shape (`config.json` decides the
/// numbers; `vocab` is the target's). The checkpoint must hold exactly these.
pub fn expected_tensors(cfg: &DflashConfig, vocab: usize) -> Vec<(String, Vec<usize>)> {
    let (d, i) = (cfg.hidden, cfg.intermediate);
    let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    let groups = cfg.hidden / cfg.conv_group;
    let mut out = vec![
        ("fc.weight".to_string(), vec![d, cfg.target_layers.len() * d]),
        ("hidden_norm.weight".into(), vec![d]),
        ("norm.weight".into(), vec![d]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![cfg.selector_rank, d],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![vocab, cfg.selector_rank],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![vocab, cfg.selector_rank],
        ),
    ];
    for l in 0..cfg.layers {
        let n = |s: &str| format!("layers.{l}.{s}");
        out.extend([
            (n("input_layernorm.weight"), vec![d]),
            (n("post_attention_layernorm.weight"), vec![d]),
            (n("self_attn.q_proj.weight"), vec![q, d]),
            (n("self_attn.k_proj.weight"), vec![kv, d]),
            (n("self_attn.v_proj.weight"), vec![kv, d]),
            (n("self_attn.o_proj.weight"), vec![d, q]),
            (n("self_attn.q_norm.weight"), vec![cfg.head_dim]),
            (n("self_attn.k_norm.weight"), vec![cfg.head_dim]),
            (n("mlp.gate_proj.weight"), vec![i, d]),
            (n("mlp.up_proj.weight"), vec![i, d]),
            (n("mlp.down_proj.weight"), vec![d, i]),
        ]);
        for conv in ["attention_conv", "mlp_conv"] {
            out.push((n(&format!("{conv}.base_kernel")), vec![2, cfg.conv_taps, d]));
            out.push((
                n(&format!("{conv}.kernel_projection.weight")),
                vec![2 * cfg.conv_taps * groups, d],
            ));
        }
    }
    out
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
    /// token table row (`TACHYON_DFLASH_MASK_ROW`).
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
    /// `TACHYON_DFLASH_QBITS` (else `TACHYON_DFLASH_BITS`), below 16, and
    /// `TACHYON_DFLASH_MASK_ROW`.
    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    /// [`Self::from_env`] over a lookup, so a bench can load variants in one
    /// process.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let bits = get("TACHYON_DFLASH_QBITS")
            .or_else(|| get("TACHYON_DFLASH_BITS"))
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|&b| b < 16);
        let mask_row = get("TACHYON_DFLASH_MASK_ROW")
            .filter(|v| !v.trim().is_empty())
            .map(std::path::PathBuf::from);
        Self { bits, mask_row }
    }
}

impl Dflash {
    /// Load the draft in `dir` (`config.json` + `model.safetensors`) for
    /// `target`, as [`DflashLoad::from_env`] says: `TACHYON_DFLASH_QBITS=8`
    /// or `4` quantizes its projections to affine groups of 64 (the
    /// codebooks stay bf16), `TACHYON_DFLASH_MASK_ROW=<file>` replaces the
    /// mask token's row.
    pub fn load(dir: impl AsRef<Path>, target: impl Into<TargetDims>) -> R<Self> {
        Self::load_with(dir, target, &DflashLoad::from_env())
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
        let map = sanitize(&store, &opts).map_err(|e| Error::Io(format!("dflash sanitize: {e}")))?;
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
        let order = logits.multiply_scalar(-1.0)?.argpartition(k as i32 - 1, -1)?;
        let cand = order.slice(&[0, 0, 0], &[1, slots as i32, k as i32], &[1, 1, 1])?;
        let unary = logits.take_along_axis(&cand, -1)?;
        let proj = self.selector.proj.forward(&rows)?.astype(DType::F32)?;
        let anchor_ids = i32_array(&[1, 1, k], &vec![anchor as i32; k])?;
        let cand_i32 = cand.astype(DType::I32)?;
        let pred_ids = if slots > 1 {
            let prev = cand_i32.slice(
                &[0, 0, 0],
                &[1, slots as i32 - 1, k as i32],
                &[1, 1, 1],
            )?;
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
        let ids = cand_i32.to_vec_i32()?;
        let scores = scores.to_vec_f32()?;
        let candidates: Vec<Vec<u32>> = (0..slots)
            .map(|e| ids[e * k..(e + 1) * k].iter().map(|&v| v as u32).collect())
            .collect();
        let picks = match path_mode() {
            PathMode::Walk => walk_path(&scores, slots, k),
            PathMode::Dp => dp_path(&scores, slots, k),
        };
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

/// Per slot, the softmax probability of the picked candidate among the slot's
/// top-k candidates, given the previous slot's pick: `scores` is
/// `[slots][k (previous pick)][k]` as in [`walk_path`]. A confidence cut
/// (`TACHYON_DFLASH_CONF`, Strata `--draft-conf`) reads it.
pub fn pick_confidence(scores: &[f32], picks: &[usize], slots: usize, k: usize) -> Vec<f32> {
    let mut prev = 0usize;
    (0..slots)
        .map(|e| {
            let base = e * k * k + prev * k;
            let row = &scores[base..base + k];
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - top).exp()).sum();
            prev = picks[e];
            (row[prev] - top).exp() / sum
        })
        .collect()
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

/// How the proposal path is chosen from the transition scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathMode {
    /// SGLang's greedy walk: the first slot's best candidate, then each
    /// slot's best successor of the previous pick (A4 below).
    Walk,
    /// The path of the largest total score (Viterbi), `TACHYON_DFLASH_PATH=dp`.
    Dp,
}

fn path_mode() -> PathMode {
    static MODE: std::sync::OnceLock<PathMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TACHYON_DFLASH_PATH").as_deref() {
        Ok("dp") => PathMode::Dp,
        _ => PathMode::Walk,
    })
}

fn argmax_f32(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Candidate index per slot of the greedy walk over `scores`
/// `[slots][k (previous pick)][k]` (slot 0's rows are all the anchor's):
/// the greedy path selection SGLang documents for DFlash candidates.
pub fn walk_path(scores: &[f32], slots: usize, k: usize) -> Vec<usize> {
    let mut picks = Vec::with_capacity(slots);
    let mut prev = 0usize;
    for e in 0..slots {
        let base = e * k * k + prev * k;
        prev = argmax_f32(&scores[base..base + k]);
        picks.push(prev);
    }
    picks
}

/// Candidate index per slot of the path with the largest summed score
/// (slot 0 scored from the anchor row), ties to the lower index.
pub fn dp_path(scores: &[f32], slots: usize, k: usize) -> Vec<usize> {
    let mut best: Vec<f32> = scores[..k].to_vec();
    let mut from = vec![vec![0usize; k]; slots];
    for e in 1..slots {
        let mut next = vec![f32::NEG_INFINITY; k];
        for c in 0..k {
            for p in 0..k {
                let v = best[p] + scores[e * k * k + p * k + c];
                if v > next[c] {
                    next[c] = v;
                    from[e][c] = p;
                }
            }
        }
        best = next;
    }
    let mut at = argmax_f32(&best);
    let mut picks = vec![0usize; slots];
    for e in (0..slots).rev() {
        picks[e] = at;
        at = from[e][at];
    }
    picks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_is_causal_in_block_and_windowed() {
        let cfg = DflashConfig {
            hidden: 32,
            intermediate: 64,
            layers: 0,
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
            eps: 1e-6,
            rope_theta: 1e4,
            block: 3,
            target_layers: vec![1],
            mask_token: 0,
            causal: true,
            window: Some(4),
            conv_taps: 2,
            conv_group: 16,
            selector_rank: 4,
            top_k: 2,
            output_multiplier: 1.0,
        };
        let rows = |len: usize, start: usize, cfg: &DflashConfig| -> Vec<String> {
            let m = block_mask(cfg, len, start);
            let total = len - start + cfg.block;
            m.chunks(total)
                .map(|r| r.iter().map(|&b| if b { '1' } else { '0' }).collect())
                .collect()
        };
        // Context positions 1..4, block 5..7; window 4 (q - k < 4).
        assert_eq!(rows(5, 1, &cfg), vec!["0111100", "0011110", "0001111"]);
        let mut open = cfg.clone();
        open.causal = false;
        open.window = None;
        assert_eq!(rows(2, 0, &open), vec!["11111", "11111", "11111"]);
    }
    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    const DIR: &str = ".cache/qwen4-35b-dflash2";
    const DIMS: TargetDims = TargetDims {
        hidden: 2048,
        vocab: 248320,
        layers: 40,
    };

    fn draft_dir() -> Option<std::path::PathBuf> {
        let dir = std::path::PathBuf::from(std::env::var_os("HOME")?).join(DIR);
        dir.join("model.safetensors").is_file().then_some(dir)
    }

    #[test]
    fn pick_confidence_is_the_softmax_of_the_row_after_the_previous_pick() {
        let (slots, k) = (2, 3);
        let mut scores = vec![0.0f32; slots * k * k];
        scores[..k].copy_from_slice(&[2.0, 0.0, 0.0]);
        scores[k * k + 2 * k..k * k + 3 * k].copy_from_slice(&[0.0, 5.0, 5.0]);
        let conf = pick_confidence(&scores, &[0, 1], slots, k);
        let z = 2.0f32.exp() + 2.0;
        assert!((conf[0] - 2.0f32.exp() / z).abs() < 1e-6);
        assert!((conf[1] - 1.0 / 3.0).abs() < 1e-6);
        let conf = pick_confidence(&scores, &[2, 1], slots, k);
        let z = 1.0 + 2.0 * 5.0f32.exp();
        assert!((conf[1] - 5.0f32.exp() / z).abs() < 1e-6);
    }

    #[test]
    fn selector_paths_match_brute_force() {
        for seed in 0..40u64 {
            let (slots, k) = (4usize, 3usize);
            let mut r = rng(seed + 1);
            // Integer-valued scores: no float ties between different paths.
            let scores: Vec<f32> = (0..slots * k * k).map(|_| (r() * 8.0).round()).collect();
            let at = |e: usize, p: usize, c: usize| scores[e * k * k + p * k + c];
            let total = |path: &[usize]| -> f32 {
                let mut t = at(0, 0, path[0]);
                for e in 1..slots {
                    t += at(e, path[e - 1], path[e]);
                }
                t
            };
            let mut best = f32::NEG_INFINITY;
            let mut path = vec![0usize; slots];
            for code in 0..k.pow(slots as u32) {
                let p: Vec<usize> = (0..slots).map(|e| code / k.pow(e as u32) % k).collect();
                best = best.max(total(&p));
                path = p;
            }
            let _ = path;
            let dp = dp_path(&scores, slots, k);
            assert_eq!(total(&dp), best, "seed {seed}: dp {dp:?}");
            // The walk is greedy: each pick is the best successor of the last.
            let walk = walk_path(&scores, slots, k);
            let mut prev = 0;
            for (e, &pick) in walk.iter().enumerate() {
                let row: Vec<f32> = (0..k).map(|c| at(e, prev, c)).collect();
                assert!(row.iter().all(|&v| v <= row[pick]));
                assert_eq!(pick, row.iter().position(|&v| v == row[pick]).unwrap());
                prev = pick;
            }
            assert!(total(&walk) <= best);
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
            let got = conv.apply(&x, &deltas, side, s).unwrap().to_vec_f32().unwrap();
            for t in 0..s {
                for c in 0..d {
                    let mut want = 0f32;
                    for j in 0..taps.min(t + 1) {
                        let coef = base[(side * taps + j) * d + c]
                            + delta[((t * 2 + side) * taps + j) * groups + c / group];
                        want += coef * h[(t - j) * d + c];
                    }
                    assert!((got[t * d + c] - want).abs() < 1e-5, "side {side} t {t} c {c}");
                }
            }
        }
    }

    #[test]
    fn config_and_tensor_header_match_checkpoint() {
        let Some(dir) = draft_dir() else {
            eprintln!("skipped: no draft in ~/{DIR}");
            return;
        };
        let cfg = DflashConfig::from_dir(&dir, DIMS).unwrap();
        assert_eq!(cfg.block, 8);
        assert_eq!(cfg.target_layers, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.capture_layers(), vec![20, 24, 28, 32, 36]);
        assert!(cfg.causal);
        assert_eq!(cfg.window, Some(2048));
        assert_eq!((cfg.conv_taps, cfg.conv_group, cfg.top_k, cfg.selector_rank), (2, 16, 16, 256));
        assert_eq!(cfg.mask_token, 248077);
        let mut f = std::fs::File::open(dir.join("model.safetensors")).unwrap();
        let mut len = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut len).unwrap();
        let mut head = vec![0u8; u64::from_le_bytes(len) as usize];
        std::io::Read::read_exact(&mut f, &mut head).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&head).unwrap();
        let mut seen = 0;
        for (name, shape) in expected_tensors(&cfg, DIMS.vocab) {
            let t = &header[&name];
            assert_eq!(t["dtype"], "BF16", "{name}");
            let got: Vec<usize> = t["shape"]
                .as_array()
                .unwrap_or_else(|| panic!("{name} not in the checkpoint"))
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(got, shape, "{name}");
            seen += 1;
        }
        assert_eq!(seen, 81);
        assert_eq!(header.as_object().unwrap().len() - 1, 81, "extra tensors");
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
            aux.slice(&[0, a as i32, 0], &[1, b as i32, 5 * 2048], &[1, 1, 1]).unwrap()
        };
        draft.append_context(&mut parts, &cut(0, 25)).unwrap();
        draft.append_context(&mut parts, &cut(25, 40)).unwrap();
        let ids = draft.block_ids(1234);
        let embeds = toy_embed(&ids).unwrap();
        let a = draft.block_hidden(&embeds, &whole).unwrap().to_vec_f32().unwrap();
        let b = draft.block_hidden(&embeds, &parts).unwrap().to_vec_f32().unwrap();
        let again = draft.block_hidden(&embeds, &whole).unwrap().to_vec_f32().unwrap();
        assert_eq!(a.len(), 8 * 2048);
        assert!(a.iter().all(|v| v.is_finite()), "non-finite draft rows");
        assert!(a.iter().any(|v| v.abs() > 1e-3));
        assert_eq!(a, again, "two runs differ");
        // bf16 matmuls of different row counts round differently.
        let rel = |x: &[f32], y: &[f32]| {
            let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) / top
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
        assert_eq!(&a[..5 * 2048], &moved[..5 * 2048], "an earlier row read a later one");
        assert_ne!(&a[5 * 2048..6 * 2048], &moved[5 * 2048..6 * 2048]);

        // A different context changes the block.
        let mut other_ctx = draft.new_cache();
        draft.append_context(&mut other_ctx, &captures(40, 6).unwrap()).unwrap();
        let c = draft.block_hidden(&embeds, &other_ctx).unwrap().to_vec_f32().unwrap();
        assert_ne!(a, c);

        // Truncating the context and appending the same rows again.
        let mut cache = draft.new_cache();
        draft.append_context(&mut cache, &aux).unwrap();
        cache.truncate(30).unwrap();
        draft.append_context(&mut cache, &cut(30, 40)).unwrap();
        let t = draft.block_hidden(&embeds, &cache).unwrap().to_vec_f32().unwrap();
        let split = rel(&a, &t);
        assert!(split < 0.05, "truncate + re-append changed the context by {split}");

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
        assert_eq!(p1.tokens, walk_path(&p1.scores, 7, 16).iter().enumerate()
            .map(|(e, &p)| p1.candidates[e][p]).collect::<Vec<_>>());
    }
}
