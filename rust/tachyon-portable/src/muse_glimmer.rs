//! Muse Glimmer 1.5 text forward over a GGUF checkpoint: pre- and post-normed
//! residual layers of gated grouped-query attention (sliding-window layers
//! with RoPE, every fourth layer full attention without it) and a SwiGLU MLP,
//! then the final norm, the head, a scale and a tanh soft cap.
//!
//! The graph follows `src/models/muse-glimmer.cpp` of llama.cpp (MIT) and
//! `modeling_muse_glimmer.py` of transformers (Apache-2.0); the code is
//! written for this crate. The weights arrive as [`Q4Affine`] matrices from
//! [`GlimmerFile`]. GGUF stores `q` and `k` for llama.cpp's RoPE on adjacent
//! pairs of head lanes; [`Device::rope`] rotates the two halves of a head, so
//! the rows of `q`, `k` and their norm weights are reordered once at load
//! (even lanes first). Scores and norms do not change under that reordering.
//!
//! A sliding layer keeps its last `window - 1` positions plus at most
//! [`TRIM_SLACK`] older ones: the cache is cut back when it passes that, not
//! on every step.

use std::path::Path;

use tachyon_core::Error;
use tachyon_model::muse_glimmer::config::GlimmerConfig;
use tachyon_model::muse_glimmer::weights::{GlimmerFile, Q4Affine};

use crate::device::{Act, AttnShape, Device};
use crate::kernels::{Linear, QuantWeights, Weights};
use crate::model::{MixerState, State, inv_freq};
use crate::reference::dequant_row;
use crate::weights::{Bytes, Floats};
use crate::{Net, Shape};

/// Positions a sliding layer keeps beyond what its window needs before it
/// cuts the cache back.
const TRIM_SLACK: usize = 256;

/// Where the weights come from: the GGUF reader, or a fixture in tests.
pub(crate) trait Source {
    fn config(&self) -> &GlimmerConfig;
    fn matrix(&self, name: &str) -> Result<Q4Affine, Error>;
    fn vector(&self, name: &str) -> Result<Vec<f32>, Error>;
}

impl Source for GlimmerFile {
    fn config(&self) -> &GlimmerConfig {
        GlimmerFile::config(self)
    }

    fn matrix(&self, name: &str) -> Result<Q4Affine, Error> {
        GlimmerFile::matrix(self, name)
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, Error> {
        GlimmerFile::vector(self, name)
    }
}

/// Whether `path` names a GGUF file, or a directory with one and no
/// safetensors shards.
pub(crate) fn is_gguf(path: &Path) -> bool {
    let gguf = |p: &Path| {
        p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    };
    if path.is_file() {
        return gguf(path);
    }
    let Ok(dir) = std::fs::read_dir(path) else {
        return false;
    };
    let (mut ggufs, mut shards) = (0, 0);
    for e in dir.flatten() {
        let p = e.path();
        if gguf(&p) {
            ggufs += 1;
        } else if p.extension().is_some_and(|x| x == "safetensors") {
            shards += 1;
        }
    }
    ggufs > 0 && shards == 0
}

struct Layer<D: Device> {
    full: bool,
    attn_norm: D::Buf,
    q: D::Weight,
    k: D::Weight,
    v: D::Weight,
    gate: D::Weight,
    o: D::Weight,
    q_norm: D::Buf,
    k_norm: D::Buf,
    post_attn_norm: D::Buf,
    ffn_norm: D::Buf,
    ffn_gate: D::Weight,
    ffn_up: D::Weight,
    ffn_down: D::Weight,
    post_ffn_norm: D::Buf,
}

pub(crate) struct MuseGlimmer<D: Device> {
    cfg: GlimmerConfig,
    embed: Linear,
    head: D::Weight,
    out_norm: D::Buf,
    unit_norm: D::Buf,
    layers: Vec<Layer<D>>,
    inv_freq: D::Buf,
    linears: usize,
    trim_slack: usize,
}

/// `new_row[i] = old_row[perm[i]]` for a matrix of 4-bit codes and groups.
fn permute_rows(m: &mut Q4Affine, perm: impl Fn(usize) -> usize) {
    let (words, groups) = (m.cols / 8, m.cols / Q4Affine::GROUP);
    let (codes, scales, biases) = (m.codes.clone(), m.scales.clone(), m.biases.clone());
    for r in 0..m.rows {
        let from = perm(r);
        m.codes[r * words..(r + 1) * words].copy_from_slice(&codes[from * words..][..words]);
        m.scales[r * groups..(r + 1) * groups].copy_from_slice(&scales[from * groups..][..groups]);
        m.biases[r * groups..(r + 1) * groups].copy_from_slice(&biases[from * groups..][..groups]);
    }
}

/// Source lane for output lane `i` of a head of `hd` lanes: the even lanes
/// come first, then the odd ones.
fn deinterleave(i: usize, hd: usize) -> usize {
    let half = hd / 2;
    if i < half { 2 * i } else { 2 * (i - half) + 1 }
}

fn permute_heads(m: &mut Q4Affine, hd: usize) {
    permute_rows(m, |r| r / hd * hd + deinterleave(r % hd, hd));
}

fn permute_vector(v: &[f32], hd: usize) -> Vec<f32> {
    (0..v.len())
        .map(|i| v[i / hd * hd + deinterleave(i % hd, hd)])
        .collect()
}

fn linear_of(m: Q4Affine, id: usize) -> Result<Linear, Error> {
    let (rows, cols) = (m.rows, m.cols);
    let group = Q4Affine::GROUP;
    if cols == 0 || !cols.is_multiple_of(group) {
        return Err(Error::InvalidConfig(format!(
            "matrix with {cols} columns is not a whole number of groups of {group}"
        )));
    }
    if m.codes.len() != rows * cols / 8 || m.scales.len() != rows * cols / group {
        return Err(Error::InvalidConfig(format!(
            "matrix {rows}x{cols} has {} code words and {} scales",
            m.codes.len(),
            m.scales.len()
        )));
    }
    let io = |e: std::io::Error| Error::Io(format!("weights into memory: {e}"));
    let packed = Bytes::owned(rows * cols / 2, |out| {
        for (o, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(&m.codes) {
            o.copy_from_slice(&w.to_le_bytes());
        }
    })
    .map_err(io)?;
    Ok(Linear {
        id,
        rows,
        cols,
        weights: Weights::Quantized(QuantWeights {
            bits: 4,
            group,
            packed,
            scales: Floats::from_f32(&m.scales).map_err(io)?,
            biases: Floats::from_f32(&m.biases).map_err(io)?,
        }),
    })
}

struct Loader<'a, D: Device, S: Source> {
    src: &'a S,
    dev: &'a mut D,
    next_id: usize,
}

impl<D: Device, S: Source> Loader<'_, D, S> {
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Q4Affine, Error> {
        let m = self.src.matrix(name)?;
        if m.rows != rows || m.cols != cols {
            return Err(Error::InvalidConfig(format!(
                "{name}: [{}, {}], expected [{rows}, {cols}]",
                m.rows, m.cols
            )));
        }
        Ok(m)
    }

    fn weight(&mut self, m: Q4Affine) -> Result<D::Weight, Error> {
        let l = linear_of(m, self.next_id)?;
        self.next_id += 1;
        self.dev.weight(l)
    }

    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<D::Weight, Error> {
        let m = self.matrix(name, rows, cols)?;
        self.weight(m)
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, Error> {
        let v = self.src.vector(name)?;
        if v.len() != len {
            return Err(Error::InvalidConfig(format!(
                "{name}: {} values, expected {len}",
                v.len()
            )));
        }
        Ok(v)
    }

    fn norm(&self, name: &str, len: usize) -> Result<D::Buf, Error> {
        self.dev.upload(&self.vector(name, len)?)
    }
}

impl<D: Device> MuseGlimmer<D> {
    pub(crate) fn load<S: Source>(src: &S, dev: &mut D) -> Result<Self, Error> {
        let c = src.config().clone();
        let (d, hd, ff) = (c.hidden, c.head_dim, c.intermediate);
        if c.kv_heads == 0
            || !c.heads.is_multiple_of(c.kv_heads)
            || hd == 0
            || !hd.is_multiple_of(2)
            || c.full_attention.len() != c.layers
            || c.sliding_window == 0
        {
            return Err(Error::InvalidConfig(
                "muse glimmer: head counts, head size, window or layer pattern are inconsistent"
                    .into(),
            ));
        }
        let (qd, kd) = (c.heads * hd, c.kv_heads * hd);
        let mut ld = Loader {
            src,
            dev,
            next_id: 0,
        };
        let embed = linear_of(ld.matrix("token_embd.weight", c.vocab, d)?, usize::MAX)?;
        let head = ld.linear("output.weight", c.vocab, d)?;
        let out_norm = ld.norm("output_norm.weight", d)?;
        let mut layers = Vec::with_capacity(c.layers);
        for (i, &full) in c.full_attention.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            let mut q = ld.matrix(&n("attn_q"), qd, d)?;
            permute_heads(&mut q, hd);
            let mut k = ld.matrix(&n("attn_k"), kd, d)?;
            permute_heads(&mut k, hd);
            let q_norm = permute_vector(&ld.vector(&n("attn_q_norm"), hd)?, hd);
            let k_norm = permute_vector(&ld.vector(&n("attn_k_norm"), hd)?, hd);
            layers.push(Layer {
                full,
                attn_norm: ld.norm(&n("attn_norm"), d)?,
                q: ld.weight(q)?,
                k: ld.weight(k)?,
                v: ld.linear(&n("attn_v"), kd, d)?,
                gate: ld.linear(&n("attn_gate"), qd, d)?,
                o: ld.linear(&n("attn_output"), d, qd)?,
                q_norm: ld.dev.upload(&q_norm)?,
                k_norm: ld.dev.upload(&k_norm)?,
                post_attn_norm: ld.norm(&n("post_attention_norm"), d)?,
                ffn_norm: ld.norm(&n("ffn_norm"), d)?,
                ffn_gate: ld.linear(&n("ffn_gate"), ff, d)?,
                ffn_up: ld.linear(&n("ffn_up"), ff, d)?,
                ffn_down: ld.linear(&n("ffn_down"), d, ff)?,
                post_ffn_norm: ld.norm(&n("post_ffw_norm"), d)?,
            });
        }
        let linears = ld.next_id;
        let unit_norm = ld.dev.upload(&vec![1.0; d])?;
        let inv_freq = ld.dev.upload(&inv_freq(c.rope_theta, hd))?;
        Ok(Self {
            cfg: c,
            embed,
            head,
            out_norm,
            unit_norm,
            layers,
            inv_freq,
            linears,
            trim_slack: TRIM_SLACK,
        })
    }

    fn attention(
        &self,
        dev: &D,
        l: &Layer<D>,
        kv: (&mut D::Buf, &mut D::Buf),
        x: &D::Buf,
        rows: usize,
        pos: usize,
    ) -> Result<D::Buf, Error> {
        let c = &self.cfg;
        let (heads, kvh, hd) = (c.heads, c.kv_heads, c.head_dim);
        let (k_cache, v_cache) = kv;
        let mut q = dev.rms_norm(&dev.linear(&l.q, x, rows)?, &l.q_norm, hd, c.rms_eps)?;
        let mut k = dev.rms_norm(&dev.linear(&l.k, x, rows)?, &l.k_norm, hd, c.rms_eps)?;
        let v = dev.linear(&l.v, x, rows)?;
        if !l.full {
            dev.rope(&mut q, &self.inv_freq, rows, heads, hd, pos)?;
            dev.rope(&mut k, &self.inv_freq, rows, kvh, hd, pos)?;
        }
        let cached = dev.len(k_cache) / (kvh * hd);
        dev.append(k_cache, &k)?;
        dev.append(v_cache, &v)?;
        let shape = AttnShape {
            rows,
            heads,
            kv_heads: kvh,
            head_dim: hd,
            offset: cached,
            scale: 1.0 / (hd as f32).sqrt(),
            window: if l.full { 0 } else { c.sliding_window },
        };
        let mut out = dev.attention(&q, k_cache, v_cache, &shape)?;
        if !l.full {
            let have = cached + rows;
            let keep = c.sliding_window - 1;
            if have > keep + self.trim_slack {
                let (from, len) = ((have - keep) * kvh * hd, keep * kvh * hd);
                *k_cache = dev.slice(k_cache, from, len)?;
                *v_cache = dev.slice(v_cache, from, len)?;
            }
        }
        let gate = dev.linear(&l.gate, x, rows)?;
        dev.mul_act(&mut out, &gate, Act::Sigmoid)?;
        dev.linear(&l.o, &out, rows)
    }

    fn layer(
        &self,
        dev: &D,
        l: &Layer<D>,
        st: &mut MixerState<D::Buf>,
        h: &mut D::Buf,
        rows: usize,
        pos: usize,
    ) -> Result<(), Error> {
        let c = &self.cfg;
        let MixerState::Attn { k, v } = st else {
            return Err(Error::InvalidConfig("layer state of another kind".into()));
        };
        let x = dev.rms_norm(h, &l.attn_norm, c.hidden, c.rms_eps)?;
        let a = self.attention(dev, l, (k, v), &x, rows, pos)?;
        let a = dev.rms_norm(&a, &l.post_attn_norm, c.hidden, c.post_norm_eps)?;
        dev.add(h, &a)?;
        let x = dev.rms_norm(h, &l.ffn_norm, c.hidden, c.rms_eps)?;
        let gate = dev.linear(&l.ffn_gate, &x, rows)?;
        let mut up = dev.linear(&l.ffn_up, &x, rows)?;
        dev.mul_act(&mut up, &gate, Act::Silu)?;
        let y = dev.linear(&l.ffn_down, &up, rows)?;
        let y = dev.rms_norm(&y, &l.post_ffn_norm, c.hidden, c.post_norm_eps)?;
        dev.add(h, &y)
    }
}

impl<D: Device> Net<D> for MuseGlimmer<D> {
    fn new_state(&self, dev: &D) -> Result<State<D::Buf>, Error> {
        let mixers = self
            .layers
            .iter()
            .map(|_| {
                Ok(MixerState::Attn {
                    k: dev.upload(&[])?,
                    v: dev.upload(&[])?,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(State::of_mixers(mixers))
    }

    fn forward(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let c = &self.cfg;
        let (rows, d) = (ids.len(), c.hidden);
        let mut emb = vec![0f32; rows * d];
        for (r, &t) in ids.iter().enumerate() {
            dequant_row(&self.embed, t as usize, &mut emb[r * d..(r + 1) * d]);
        }
        let mut h = dev.rms_norm(&dev.upload(&emb)?, &self.unit_norm, d, c.rms_eps)?;
        let pos = st.len;
        for (l, ms) in self.layers.iter().zip(st.mixers_mut()) {
            self.layer(dev, l, ms, &mut h, rows, pos)?;
        }
        st.len += rows;
        if !want_logits {
            dev.sync()?;
            return Ok(None);
        }
        let last = dev.slice(&h, (rows - 1) * d, d)?;
        let x = dev.rms_norm(&last, &self.out_norm, d, c.rms_eps)?;
        let mut logits = dev.download(&dev.linear(&self.head, &x, 1)?)?;
        let cap = c.logit_softcap;
        for v in &mut logits {
            *v *= c.logit_scale;
            if cap > 0.0 {
                *v = (*v * (1.0 / cap)).tanh() * cap;
            }
        }
        Ok(Some(logits))
    }

    fn linears(&self) -> usize {
        self.linears
    }

    fn shape(&self) -> Shape {
        let c = &self.cfg;
        Shape {
            family: "muse_glimmer",
            layers: c.layers,
            hidden: c.hidden,
            experts: 0,
            top_k: 0,
            vocab: c.vocab,
            eos: c.eos.clone(),
        }
    }
}

#[cfg(test)]
mod tests;
