//! Muse Glimmer 1.5 on the Apple GPU, through MLX.
//!
//! Matrices stay in 4-bit affine form (`w = scale * q + bias` per group of
//! 32), converted from `Q4_K` blocks by the loader without requantizing.
//! Every quantized product goes through [`Linear`], so another `Q4_K`
//! implementation can replace the MLX one without touching the graph.

use std::path::Path;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::cache::Cache;
use super::config::GlimmerConfig;
use super::weights::{GlimmerFile, Q4Affine};
use crate::qwen4::ops::{dtype_of, to_dtype};
use crate::qwen4::weights::i32_array;

type R<T> = Result<T, Error>;

/// Passes of more rows than this evaluate after every layer.
const EVAL_EACH_LAYER_ROWS: usize = 64;

/// Where the model reads its tensors from: the GGUF, or a test fixture.
pub trait WeightSource {
    fn config(&self) -> &GlimmerConfig;
    fn matrix(&self, name: &str) -> R<Q4Affine>;
    fn vector(&self, name: &str) -> R<Vec<f32>>;
}

impl WeightSource for GlimmerFile {
    fn config(&self) -> &GlimmerConfig {
        GlimmerFile::config(self)
    }
    fn matrix(&self, name: &str) -> R<Q4Affine> {
        GlimmerFile::matrix(self, name)
    }
    fn vector(&self, name: &str) -> R<Vec<f32>> {
        GlimmerFile::vector(self, name)
    }
}

/// Number formats of the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Precision {
    /// Inputs and outputs of the matrix products, attention and norms.
    pub activations: DType,
    /// The residual stream.
    pub residual: DType,
    /// Scales and biases of the layer matrices.
    pub affine: DType,
    /// Keys and values in the cache.
    pub kv: DType,
}

impl Precision {
    pub const fn uniform(d: DType) -> Self {
        Self {
            activations: d,
            residual: d,
            affine: d,
            kv: d,
        }
    }
}

/// f16 everywhere: on the real checkpoint its logits stay within 0.03 of
/// f32 activations with f16 scales, where bf16 is off by 0.5, and the
/// largest activation seen is about 1400 against f16's 65504.
impl Default for Precision {
    fn default() -> Self {
        Self::uniform(DType::F16)
    }
}

/// A 4-bit affine matrix `[rows, cols]` applied as `x @ w.T`.
pub struct Linear {
    codes: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
}

impl Linear {
    fn new(m: &Q4Affine, affine: DType) -> R<Self> {
        let words = m.cols / 8;
        let mut bytes = Vec::with_capacity(m.codes.len() * 4);
        for w in &m.codes {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let groups = m.cols / Q4Affine::GROUP;
        let codes = MlxArray::from_bytes(&[m.rows, words], DType::U32, &bytes)?;
        let scales = to_dtype(&MlxArray::from_f32(&[m.rows, groups], &m.scales)?, affine)?;
        let biases = to_dtype(&MlxArray::from_f32(&[m.rows, groups], &m.biases)?, affine)?;
        tachyon_mlx::eval(&[codes.try_clone()?, scales.try_clone()?, biases.try_clone()?])?;
        Ok(Self {
            codes,
            scales,
            biases,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        let y = tachyon_mlx::qmm(
            x,
            &self.codes,
            &self.scales,
            Some(&self.biases),
            true,
            Q4Affine::GROUP as i32,
            4,
            "affine",
        )?;
        to_dtype(&y, dtype_of(x)?)
    }

    fn rows(&self, ids: &MlxArray, out: DType) -> R<MlxArray> {
        let w = self.codes.take(ids, 0)?;
        let s = self.scales.take(ids, 0)?;
        let b = self.biases.take(ids, 0)?;
        to_dtype(
            &w.dequantize(&s, Some(&b), Q4Affine::GROUP as i32, 4, "affine")?,
            out,
        )
    }

    fn bytes(&self) -> usize {
        let sb = |a: &MlxArray| a.shape().iter().product::<usize>() * 4;
        sb(&self.codes) + sb(&self.scales) / 2 + sb(&self.biases) / 2
    }
}

/// A norm weight, or a constant folded into the attention scale.
struct QkNorm {
    weight: Option<MlxArray>,
    factor: f32,
}

impl QkNorm {
    fn new(w: &[f32], dtype: DType) -> R<Self> {
        let first = *w
            .first()
            .ok_or_else(|| Error::InvalidConfig("empty qk norm".into()))?;
        if w.iter().all(|&x| x == first) {
            return Ok(Self {
                weight: None,
                factor: first,
            });
        }
        Ok(Self {
            weight: Some(vector(w, dtype)?),
            factor: 1.0,
        })
    }
}

fn vector(w: &[f32], dtype: DType) -> R<MlxArray> {
    to_dtype(&MlxArray::from_f32(&[w.len()], w)?, dtype)
}

struct Layer {
    full: bool,
    attn_norm: MlxArray,
    post_attn_norm: MlxArray,
    ffn_norm: MlxArray,
    post_ffn_norm: MlxArray,
    q_norm: QkNorm,
    k_norm: QkNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    o: Linear,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

pub struct Model {
    cfg: GlimmerConfig,
    prec: Precision,
    embedding: Linear,
    layers: Vec<Layer>,
    final_norm: MlxArray,
    head: Linear,
    ranges: std::cell::RefCell<Option<Vec<[f32; 5]>>>,
}

/// Rows of the previous layer's output captured before the listed layers.
type Captured = Option<MlxArray>;

impl Model {
    pub fn load(path: &Path) -> R<Model> {
        Self::load_with(path, Precision::default())
    }

    pub fn load_with(path: &Path, prec: Precision) -> R<Model> {
        Self::from_source(&GlimmerFile::open(path)?, prec)
    }

    pub fn from_source(src: &dyn WeightSource, prec: Precision) -> R<Model> {
        let cfg = src.config().clone();
        let act = prec.activations;
        let res = prec.residual;
        let mat = |name: &str, affine: DType| Linear::new(&src.matrix(name)?, affine);
        let embedding = mat("token_embd.weight", DType::F32)?;
        let head = mat("output.weight", DType::F32)?;
        let final_norm = vector(&src.vector("output_norm.weight")?, res)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let m = |s: &str| mat(&format!("blk.{i}.{s}.weight"), prec.affine);
            let v = |s: &str, d: DType| vector(&src.vector(&format!("blk.{i}.{s}.weight"))?, d);
            layers.push(Layer {
                full: cfg.full_attention[i],
                attn_norm: v("attn_norm", res)?,
                post_attn_norm: v("post_attention_norm", act)?,
                ffn_norm: v("ffn_norm", res)?,
                post_ffn_norm: v("post_ffw_norm", act)?,
                q_norm: QkNorm::new(&src.vector(&format!("blk.{i}.attn_q_norm.weight"))?, act)?,
                k_norm: QkNorm::new(&src.vector(&format!("blk.{i}.attn_k_norm.weight"))?, act)?,
                q: m("attn_q")?,
                k: m("attn_k")?,
                v: m("attn_v")?,
                gate: m("attn_gate")?,
                o: m("attn_output")?,
                ffn_gate: m("ffn_gate")?,
                ffn_up: m("ffn_up")?,
                ffn_down: m("ffn_down")?,
            });
        }
        Ok(Model {
            cfg,
            prec,
            embedding,
            layers,
            final_norm,
            head,
            ranges: std::cell::RefCell::new(None),
        })
    }

    /// Diagnostic: while on, every layer records the largest absolute value of
    /// its attention output, the residual after attention, the MLP
    /// activation, the MLP output (before its post norm) and the residual
    /// after the layer, which bound what a narrower number format must hold.
    /// Each record evaluates the graph, so leave it off when decoding.
    pub fn measure_ranges(&self, on: bool) {
        *self.ranges.borrow_mut() = on.then(Vec::new);
    }

    /// The records since [`Self::measure_ranges`] or the last call.
    pub fn take_ranges(&self) -> Vec<[f32; 5]> {
        self.ranges
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn note_ranges(&self, parts: [&MlxArray; 5]) -> R<()> {
        if self.ranges.borrow().is_none() {
            return Ok(());
        }
        let mut row = [0f32; 5];
        for (slot, a) in row.iter_mut().zip(parts) {
            let m = to_dtype(a, DType::F32)?.abs()?.max(&[0, 1, 2], false)?;
            *slot = m.to_vec_f32()?[0];
        }
        if let Some(v) = self.ranges.borrow_mut().as_mut() {
            v.push(row);
        }
        Ok(())
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.cfg
    }

    pub fn precision(&self) -> Precision {
        self.prec
    }

    pub fn new_cache(&self) -> Cache {
        Cache::new(&self.cfg, self.prec.kv)
    }

    /// Bytes of the weights on the device.
    pub fn weight_bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .flat_map(|l| {
                [
                    &l.q,
                    &l.k,
                    &l.v,
                    &l.gate,
                    &l.o,
                    &l.ffn_gate,
                    &l.ffn_up,
                    &l.ffn_down,
                ]
            })
            .map(Linear::bytes)
            .sum();
        layers + self.embedding.bytes() + self.head.bytes()
    }

    /// Raw table rows `[1, n, d]` (no norm), in the residual precision.
    pub fn embed(&self, ids: &[u32]) -> R<MlxArray> {
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(Error::InvalidConfig(format!(
                "glimmer: token id {bad} is outside the vocabulary of {}",
                self.cfg.vocab
            )));
        }
        let idx = i32_array(
            &[ids.len()],
            &ids.iter().map(|&t| t as i32).collect::<Vec<_>>(),
        )?;
        self.embed_ids(&idx)
    }

    fn embed_ids(&self, ids: &MlxArray) -> R<MlxArray> {
        let rows = self.embedding.rows(ids, self.prec.residual)?;
        let n = rows.shape()[0];
        rows.reshape(&[1, n as i64, self.cfg.hidden as i64])
    }

    /// The plain head product `[1, n, vocab]` in f32 for final-normed rows
    /// `h`: no logit scale, no softcap.
    pub fn head_raw(&self, h: &MlxArray) -> R<MlxArray> {
        self.head.forward(&to_dtype(h, DType::F32)?)
    }

    /// Logits `[1, n, vocab]` in f32 for final-normed rows `h`.
    pub fn head(&self, h: &MlxArray) -> R<MlxArray> {
        let y = self.head_raw(h)?.multiply_scalar(self.cfg.logit_scale)?;
        let cap = self.cfg.logit_softcap;
        if cap == 0.0 {
            return Ok(y);
        }
        // tanh(t) = 2 sigmoid(2t) - 1
        y.multiply_scalar(2.0 / cap)?
            .sigmoid()?
            .multiply_scalar(2.0)?
            .subtract_scalar(1.0)?
            .multiply_scalar(cap)
    }

    /// Final-normed hidden rows `[1, n, d]`; with `capture`, also the
    /// residual entering each listed layer (an index equal to the layer
    /// count is the output of the last one), concatenated on the last axis.
    pub fn forward(
        &self,
        ids: &[u32],
        cache: &mut Cache,
        capture: &[usize],
    ) -> R<(MlxArray, Option<MlxArray>)> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("glimmer forward: no tokens".into()));
        }
        let mut hidden = Vec::new();
        let mut caps = Vec::new();
        let passes = ids.len().div_ceil(cache.max_rows());
        for (i, chunk) in ids.chunks(cache.max_rows()).enumerate() {
            let x = self.embed_norm(&self.embed(chunk)?)?;
            let (x, cap) = self.trunk(x, cache, capture)?;
            hidden.push(self.final_norm(&x)?);
            caps.extend(cap);
            self.settle(cache, i + 1 < passes)?;
        }
        Ok((join(hidden)?, join_opt(caps)?))
    }

    /// Append `ids` to the cache without computing logits.
    pub fn extend(&self, ids: &[u32], cache: &mut Cache) -> R<()> {
        let passes = ids.len().div_ceil(cache.max_rows());
        for (i, chunk) in ids.chunks(cache.max_rows()).enumerate() {
            let x = self.embed_norm(&self.embed(chunk)?)?;
            self.trunk(x, cache, &[])?;
            self.settle(cache, i + 1 < passes)?;
        }
        Ok(())
    }

    /// Logits `[1, vocab]` of the last row only.
    pub fn forward_last(&self, ids: &[u32], cache: &mut Cache) -> R<MlxArray> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("glimmer forward: no tokens".into()));
        }
        let mut last = None;
        let passes = ids.len().div_ceil(cache.max_rows());
        for (i, chunk) in ids.chunks(cache.max_rows()).enumerate() {
            let x = self.embed_norm(&self.embed(chunk)?)?;
            last = Some(self.trunk(x, cache, &[])?.0);
            self.settle(cache, i + 1 < passes)?;
        }
        self.last_logits(&last.expect("non-empty"))
    }

    /// [`Self::forward_last`] for one token still on the device (`ids` is
    /// `[1]` i32).
    pub fn forward_last_ids(&self, ids: &MlxArray, cache: &mut Cache) -> R<MlxArray> {
        let x = self.embed_norm(&self.embed_ids(ids)?)?;
        let x = self.trunk(x, cache, &[])?.0;
        self.last_logits(&x)
    }

    fn last_logits(&self, x: &MlxArray) -> R<MlxArray> {
        let n = x.shape()[1] as i32;
        let d = self.cfg.hidden as i32;
        let row = x.slice(&[0, n - 1, 0], &[1, n, d], &[1, 1, 1])?;
        let h = self.final_norm(&row)?;
        let logits = self.head(&h)?;
        logits.reshape(&[1, self.cfg.vocab as i64])
    }

    /// Between the passes of one oversize call: evaluate what the next pass
    /// reads, so the graphs of earlier passes are not kept alive.
    fn settle(&self, cache: &Cache, more: bool) -> R<()> {
        if more {
            tachyon_mlx::eval(&cache.arrays())?;
        }
        Ok(())
    }

    fn embed_norm(&self, x: &MlxArray) -> R<MlxArray> {
        x.rms_norm(None, self.cfg.rms_eps)
    }

    fn final_norm(&self, x: &MlxArray) -> R<MlxArray> {
        to_dtype(
            &x.rms_norm(Some(&self.final_norm), self.cfg.rms_eps)?,
            self.prec.activations,
        )
    }

    fn trunk(&self, x: MlxArray, cache: &mut Cache, capture: &[usize]) -> R<(MlxArray, Captured)> {
        let n = x.shape()[1];
        let ring_mask = cache.ring_mask(n)?;
        let mut x = x;
        let mut caps = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if capture.contains(&i) {
                caps.push((i, x.try_clone()?));
            }
            x = self.layer(layer, i, x, cache, ring_mask.as_ref())?;
            // A prefill chunk evaluated only at its end keeps every layer's
            // intermediates alive at once (about 5 MB a row on the 52-layer
            // model); decode and verification stay one lazy graph.
            if n > EVAL_EACH_LAYER_ROWS {
                tachyon_mlx::eval(std::slice::from_ref(&x))?;
            }
        }
        if capture.contains(&self.layers.len()) {
            caps.push((self.layers.len(), x.try_clone()?));
        }
        cache.advance(n);
        let cap = if capture.is_empty() {
            None
        } else {
            let mut parts = Vec::with_capacity(capture.len());
            for want in capture {
                let found = caps.iter().find(|(i, _)| i == want).ok_or_else(|| {
                    Error::InvalidConfig(format!("glimmer capture: no layer {want}"))
                })?;
                parts.push(&found.1);
            }
            Some(tachyon_mlx::concatenate(&parts, 2)?)
        };
        Ok((x, cap))
    }

    fn layer(
        &self,
        l: &Layer,
        index: usize,
        x: MlxArray,
        cache: &mut Cache,
        ring_mask: Option<&MlxArray>,
    ) -> R<MlxArray> {
        let cfg = &self.cfg;
        let act = self.prec.activations;
        let res = self.prec.residual;
        let n = x.shape()[1];
        let (heads, kv_heads, hd) = (cfg.heads as i64, cfg.kv_heads as i64, cfg.head_dim as i64);
        let split = |t: MlxArray, h: i64| -> R<MlxArray> {
            t.reshape(&[1, n as i64, h, hd])?.transpose(&[0, 2, 1, 3])
        };

        let h = to_dtype(&x.rms_norm(Some(&l.attn_norm), cfg.rms_eps)?, act)?;
        let q = split(l.q.forward(&h)?, heads)?;
        let k = split(l.k.forward(&h)?, kv_heads)?;
        let v = split(l.v.forward(&h)?, kv_heads)?;
        let q = q.rms_norm(l.q_norm.weight.as_ref(), cfg.rms_eps)?;
        let k = k.rms_norm(l.k_norm.weight.as_ref(), cfg.rms_eps)?;
        let offset = cache.len() as i32;
        let (q, k) = if l.full {
            (q, k)
        } else {
            (
                q.rope(hd as i32, true, Some(cfg.rope_theta), 1.0, offset)?,
                k.rope(hd as i32, true, Some(cfg.rope_theta), 1.0, offset)?,
            )
        };
        let kvd = self.prec.kv;
        let (keys, values) = cache.append(index, &to_dtype(&k, kvd)?, &to_dtype(&v, kvd)?)?;
        let scale = l.q_norm.factor * l.k_norm.factor / (cfg.head_dim as f32).sqrt();
        let q = to_dtype(&q, kvd)?;
        let attn = if l.full {
            let mode = if n > 1 { "causal" } else { "" };
            q.scaled_dot_product_attention(&keys, &values, scale, None, mode)?
        } else {
            q.scaled_dot_product_attention(&keys, &values, scale, ring_mask, "")?
        };
        let attn =
            to_dtype(&attn, act)?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[1, n as i64, heads * hd])?;
        let attn = attn.multiply(&l.gate.forward(&h)?.sigmoid()?)?;
        let attn_out = l.o.forward(&attn)?;
        let attn = attn_out.rms_norm(Some(&l.post_attn_norm), cfg.post_norm_eps)?;
        let x = x.add(&to_dtype(&attn, res)?)?;

        let h = to_dtype(&x.rms_norm(Some(&l.ffn_norm), cfg.rms_eps)?, act)?;
        let gated = l
            .ffn_gate
            .forward(&h)?
            .silu()?
            .multiply(&l.ffn_up.forward(&h)?)?;
        let ffn = l.ffn_down.forward(&gated)?;
        let post = ffn.rms_norm(Some(&l.post_ffn_norm), cfg.post_norm_eps)?;
        let out = x.add(&to_dtype(&post, res)?)?;
        self.note_ranges([&attn_out, &x, &gated, &ffn, &out])?;
        Ok(out)
    }
}

fn join(parts: Vec<MlxArray>) -> R<MlxArray> {
    if parts.len() == 1 {
        return Ok(parts.into_iter().next().expect("one part"));
    }
    let refs: Vec<&MlxArray> = parts.iter().collect();
    tachyon_mlx::concatenate(&refs, 1)
}

fn join_opt(parts: Vec<MlxArray>) -> R<Option<MlxArray>> {
    if parts.is_empty() {
        Ok(None)
    } else {
        join(parts).map(Some)
    }
}

#[cfg(test)]
mod real;
#[cfg(test)]
mod tests;
