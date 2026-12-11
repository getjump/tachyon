//! Qwen4 (qwen4_exp) text forward on host f32 activations, single sequence.
//! Follows the reference op for op: hyper-connection streams with gated
//! residuals, GatedDeltaNet, gated full attention with partial RoPE, top-k
//! MoE with a gated shared expert, and the n-gram PLE site. QSA sparse
//! attention is not ported: attention is dense at every length.

use tachyon_core::Error;
use tachyon_core::config::LayerType;
use tachyon_model::qwen4::config::{OutputGate, PleConfig, Qwen4Config};

use crate::kernels::{Attention, Gdn, Kernels, Linear, QuantWeights, Weights};
use crate::reference::{dequant_row, dot};
use crate::weights::{Checkpoint, Tensor};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn rms_factor(x: &[f32], eps: f32) -> f32 {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (ms + eps).sqrt()
}

/// `x <- rms_norm(x) * w` over every `group`-wide slice of `x`; `w` spans a
/// whole number of groups and repeats along `x`.
fn rms_norm(x: &mut [f32], w: &[f32], group: usize, eps: f32) {
    let per = w.len() / group;
    for (i, g) in x.chunks_exact_mut(group).enumerate() {
        let f = rms_factor(g, eps);
        let j = i % per;
        let wg = &w[j * group..(j + 1) * group];
        for (v, wv) in g.iter_mut().zip(wg) {
            *v = *v * f * wv;
        }
    }
}

/// `x / sqrt(sum(x^2) + 1e-6) * scale` per `group`-wide slice.
fn l2_norm(x: &mut [f32], group: usize, scale: f32) {
    for g in x.chunks_exact_mut(group) {
        let f = scale / (g.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        for v in g.iter_mut() {
            *v *= f;
        }
    }
}

fn run(k: &dyn Kernels, w: &Linear, x: &[f32], rows: usize) -> Result<Vec<f32>, Error> {
    let mut y = vec![0f32; rows * w.rows];
    k.linear(w, x, rows, &mut y)?;
    Ok(y)
}

/// Depthwise causal conv: `input: [len, channels]`, `w: [channels, taps]`,
/// output row `t` reads input rows `t + j * dilation`.
fn depthwise(
    input: &[f32],
    w: &[f32],
    channels: usize,
    taps: usize,
    dilation: usize,
    rows: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * channels];
    for t in 0..rows {
        let o = &mut out[t * channels..(t + 1) * channels];
        for j in 0..taps {
            let src = &input[(t + j * dilation) * channels..(t + j * dilation + 1) * channels];
            for c in 0..channels {
                o[c] += src[c] * w[c * taps + j];
            }
        }
    }
    out
}

struct GatedRes {
    norm: Vec<f32>,
    down: Linear,
    up: Linear,
    combine: bool,
}

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct DeltaNet {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    out: Linear,
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

enum Mixer {
    Attn(Attn),
    DeltaNet(DeltaNet),
}

struct Moe {
    router: Vec<f32>,
    gate: Vec<Linear>,
    up: Vec<Linear>,
    down: Vec<Linear>,
    sh_gate: Linear,
    sh_up: Linear,
    sh_down: Linear,
    sh_g: Linear,
}

struct Ple {
    cfg: PleConfig,
    tables: Vec<Linear>,
    key: Linear,
    value: Linear,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

struct Layer {
    mixer: Mixer,
    moe: Moe,
    attn_hc: GatedRes,
    mlp_hc: GatedRes,
    ple: Option<Ple>,
}

#[derive(Default)]
pub(crate) struct LayerState {
    k: Vec<f32>,
    v: Vec<f32>,
    conv: Vec<f32>,
    rec: Vec<f32>,
    ple_conv: Vec<f32>,
    ple_prev: Vec<u32>,
}

pub(crate) struct State {
    layers: Vec<LayerState>,
    pub(crate) len: usize,
}

impl State {
    pub(crate) fn kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.k.len() + l.v.len() + l.conv.len() + l.rec.len() + l.ple_conv.len()) * 4)
            .sum()
    }
}

struct Loader<'a> {
    ck: &'a Checkpoint,
    kernels: &'a mut dyn Kernels,
    group: usize,
    next_id: usize,
    linears: usize,
}

impl Loader<'_> {
    fn quantized(&mut self, w: &Tensor, s: &Tensor, b: &Tensor) -> Result<Linear, Error> {
        let bad = |what: String| Error::InvalidConfig(format!("{}: {what}", w.name));
        if w.shape.len() != 2
            || s.shape.len() != 2
            || s.shape != b.shape
            || s.shape[0] != w.shape[0]
        {
            return Err(bad(format!(
                "shapes {:?} {:?} {:?}",
                w.shape, s.shape, b.shape
            )));
        }
        let (rows, words, groups) = (w.shape[0], w.shape[1], s.shape[1]);
        let cols = groups * self.group;
        let bits = words * 32 / cols;
        if bits * cols != words * 32 || !matches!(bits, 2 | 4 | 8) {
            return Err(bad(format!(
                "{words} packed words per row for {cols} inputs (group {}): unsupported bit width",
                self.group
            )));
        }
        self.finish(
            rows,
            cols,
            Weights::Quantized(QuantWeights {
                bits: bits as u32,
                group: self.group,
                packed: w.bytes.clone(),
                scales: s.floats()?,
                biases: b.floats()?,
            }),
        )
    }

    fn finish(&mut self, rows: usize, cols: usize, weights: Weights) -> Result<Linear, Error> {
        let linear = Linear {
            id: self.next_id,
            rows,
            cols,
            weights,
        };
        self.next_id += 1;
        self.linears += 1;
        self.kernels.prepare(&linear)?;
        Ok(linear)
    }

    fn linear(&mut self, prefix: &str) -> Result<Linear, Error> {
        let w = self.ck.get(&format!("{prefix}.weight"))?;
        if self.ck.has(&format!("{prefix}.scales")) {
            let s = self.ck.get(&format!("{prefix}.scales"))?;
            let b = self.ck.get(&format!("{prefix}.biases"))?;
            return self.quantized(&w, &s, &b);
        }
        if w.shape.len() != 2 {
            return Err(Error::InvalidConfig(format!(
                "{}: shape {:?}",
                w.name, w.shape
            )));
        }
        let floats = w.floats()?;
        self.finish(w.shape[0], w.shape[1], Weights::Dense(floats))
    }

    fn experts(&mut self, prefix: &str, n: usize) -> Result<Vec<Linear>, Error> {
        let w = self.ck.get(&format!("{prefix}.weight"))?;
        let s = self.ck.get(&format!("{prefix}.scales"))?;
        let b = self.ck.get(&format!("{prefix}.biases"))?;
        if w.shape.first() != Some(&n) {
            return Err(Error::InvalidConfig(format!(
                "{}: shape {:?} for {n} experts",
                w.name, w.shape
            )));
        }
        (0..n)
            .map(|e| self.quantized(&w.select(e)?, &s.select(e)?, &b.select(e)?))
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.ck.get(name)?.to_f32()
    }

    fn conv(&self, name: &str, channels: usize, taps: usize) -> Result<Vec<f32>, Error> {
        let t = self.ck.get(name)?;
        if t.numel() != channels * taps || t.shape.first() != Some(&channels) {
            return Err(Error::InvalidConfig(format!(
                "{name}: shape {:?}, expected [{channels}, {taps}, 1]",
                t.shape
            )));
        }
        t.to_f32()
    }

    fn gated(&mut self, prefix: &str, combine: bool, c: &Qwen4Config) -> Result<GatedRes, Error> {
        let g = GatedRes {
            norm: self.floats(&format!("{prefix}.hc_norm.weight"))?,
            down: self.linear(&format!("{prefix}.input_mix_weight_down"))?,
            up: self.linear(&format!("{prefix}.input_mix_weight_up"))?,
            combine,
        };
        let want = c.lowrank + if combine { c.hc } else { 0 };
        if g.down.rows != want || g.up.cols != c.lowrank || g.up.rows != c.hc * c.hidden {
            return Err(Error::InvalidConfig(format!(
                "{prefix}: mix weights [{}, {}] and [{}, {}] do not match lowrank {} hc {} hidden {}",
                g.down.rows, g.down.cols, g.up.rows, g.up.cols, c.lowrank, c.hc, c.hidden
            )));
        }
        Ok(g)
    }
}

pub(crate) struct Model {
    pub(crate) cfg: Qwen4Config,
    embed: Linear,
    lm_head: Linear,
    mixer: GatedRes,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
    pub(crate) linears: usize,
}

impl Model {
    pub(crate) fn load(
        ck: &Checkpoint,
        cfg: Qwen4Config,
        kernels: &mut dyn Kernels,
    ) -> Result<Self, Error> {
        let c = &cfg;
        if c.quant.mode != "affine" {
            return Err(Error::InvalidConfig(format!(
                "the portable backend reads affine-quantized checkpoints, got {:?}",
                c.quant.mode
            )));
        }
        if !c.n_heads.is_multiple_of(c.n_kv_heads)
            || !c
                .linear
                .num_value_heads
                .is_multiple_of(c.linear.num_key_heads)
        {
            return Err(Error::InvalidConfig("head counts do not divide".into()));
        }
        let mut ld = Loader {
            ck,
            kernels,
            group: c.quant.group_size,
            next_id: 0,
            linears: 0,
        };
        let embed = ld.linear("model.embed_tokens")?;
        let lm_head = if ck.has("lm_head.weight") {
            ld.linear("lm_head")?
        } else if c.tie_word_embeddings {
            embed.clone()
        } else {
            return Err(Error::InvalidConfig("checkpoint has no lm_head".into()));
        };
        let mixer = ld.gated("model.hyper_connection_mixer", false, c)?;

        let lin = &c.linear;
        let conv_dim =
            2 * lin.num_key_heads * lin.key_head_dim + lin.num_value_heads * lin.value_head_dim;
        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let p = format!("model.layers.{i}");
            let mixer = match c.layer_types[i] {
                LayerType::FullAttention => {
                    let a = format!("{p}.self_attn");
                    Mixer::Attn(Attn {
                        q: ld.linear(&format!("{a}.q_proj"))?,
                        k: ld.linear(&format!("{a}.k_proj"))?,
                        v: ld.linear(&format!("{a}.v_proj"))?,
                        o: ld.linear(&format!("{a}.o_proj"))?,
                        q_norm: ld.floats(&format!("{a}.q_norm.weight"))?,
                        k_norm: ld.floats(&format!("{a}.k_norm.weight"))?,
                    })
                }
                LayerType::LinearAttention => {
                    let a = format!("{p}.linear_attn");
                    Mixer::DeltaNet(DeltaNet {
                        qkv: ld.linear(&format!("{a}.in_proj_qkv"))?,
                        z: ld.linear(&format!("{a}.in_proj_z"))?,
                        b: ld.linear(&format!("{a}.in_proj_b"))?,
                        a: ld.linear(&format!("{a}.in_proj_a"))?,
                        out: ld.linear(&format!("{a}.out_proj"))?,
                        conv: ld.conv(
                            &format!("{a}.conv1d.weight"),
                            conv_dim,
                            lin.conv_kernel_dim,
                        )?,
                        a_log: ld.floats(&format!("{a}.A_log"))?,
                        dt_bias: ld.floats(&format!("{a}.dt_bias"))?,
                        norm: ld.floats(&format!("{a}.norm.weight"))?,
                    })
                }
            };
            let m = format!("{p}.mlp");
            let moe = Moe {
                router: ld.floats(&format!("{m}.gate.weight"))?,
                gate: ld.experts(&format!("{m}.switch_mlp.gate_proj"), c.n_experts)?,
                up: ld.experts(&format!("{m}.switch_mlp.up_proj"), c.n_experts)?,
                down: ld.experts(&format!("{m}.switch_mlp.down_proj"), c.n_experts)?,
                sh_gate: ld.linear(&format!("{m}.shared_expert.gate_proj"))?,
                sh_up: ld.linear(&format!("{m}.shared_expert.up_proj"))?,
                sh_down: ld.linear(&format!("{m}.shared_expert.down_proj"))?,
                sh_g: ld.linear(&format!("{m}.shared_expert_gate"))?,
            };
            if moe.router.len() != c.n_experts * c.hidden {
                return Err(Error::InvalidConfig(format!(
                    "{m}.gate.weight: {} values for {} experts x {}",
                    moe.router.len(),
                    c.n_experts,
                    c.hidden
                )));
            }
            let ple = match c.ple.iter().find(|s| s.layer == i) {
                Some(site) => Some(load_ple(&mut ld, &p, site, c)?),
                None => None,
            };
            layers.push(Layer {
                mixer,
                moe,
                attn_hc: ld.gated(&format!("{p}.attn_hyper_connection"), true, c)?,
                mlp_hc: ld.gated(&format!("{p}.mlp_hyper_connection"), true, c)?,
                ple,
            });
        }

        let half = c.rope_dim / 2;
        let inv_freq = (0..half)
            .map(|i| (c.rope_theta as f64).powf(-2.0 * i as f64 / c.rope_dim as f64) as f32)
            .collect();
        let linears = ld.linears;
        Ok(Self {
            cfg,
            embed,
            lm_head,
            mixer,
            layers,
            inv_freq,
            linears,
        })
    }

    pub(crate) fn new_state(&self) -> State {
        let c = &self.cfg;
        let lin = &c.linear;
        let conv_dim =
            2 * lin.num_key_heads * lin.key_head_dim + lin.num_value_heads * lin.value_head_dim;
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let mut s = LayerState::default();
                if let Mixer::DeltaNet(_) = l.mixer {
                    s.conv = vec![0.0; (lin.conv_kernel_dim - 1) * conv_dim];
                    s.rec = vec![0.0; lin.num_value_heads * lin.value_head_dim * lin.key_head_dim];
                }
                if let Some(p) = &l.ple {
                    s.ple_conv = vec![0.0; p.cfg.state_len * c.hc * c.hidden];
                    s.ple_prev = vec![p.cfg.ngram.eos; p.cfg.ngram.size - 1];
                }
                s
            })
            .collect();
        State { layers, len: 0 }
    }

    /// Runs `ids` after the state's tokens; returns the next-token logits of
    /// the last row when `want_logits`.
    pub(crate) fn forward(
        &self,
        k: &dyn Kernels,
        st: &mut State,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let c = &self.cfg;
        let (d, hc, rows) = (c.hidden, c.hc, ids.len());
        let width = hc * d;
        let mut h = vec![0f32; rows * width];
        let mut row = vec![0f32; d];
        for (s, &t) in ids.iter().enumerate() {
            dequant_row(&self.embed, t as usize, &mut row);
            for j in 0..hc {
                h[s * width + j * d..s * width + (j + 1) * d].copy_from_slice(&row);
            }
        }
        let offset = st.len;
        for (layer, ls) in self.layers.iter().zip(st.layers.iter_mut()) {
            self.layer(k, layer, ls, &mut h, ids, offset)?;
        }
        st.len += rows;
        if !want_logits {
            return Ok(None);
        }
        let (x, _) = self.gated_residual(k, &self.mixer, &h[(rows - 1) * width..], 1)?;
        Ok(Some(run(k, &self.lm_head, &x, 1)?))
    }

    fn layer(
        &self,
        k: &dyn Kernels,
        layer: &Layer,
        ls: &mut LayerState,
        h: &mut [f32],
        ids: &[u32],
        offset: usize,
    ) -> Result<(), Error> {
        let rows = ids.len();
        if let Some(p) = &layer.ple {
            let add = self.ple(k, p, ls, h, ids)?;
            for (a, b) in h.iter_mut().zip(&add) {
                *a += b;
            }
        }
        let (x, inject) = self.gated_residual(k, &layer.attn_hc, h, rows)?;
        let y = match &layer.mixer {
            Mixer::Attn(a) => self.attention(k, a, ls, &x, rows, offset)?,
            Mixer::DeltaNet(g) => self.delta_net(k, g, ls, &x, rows)?,
        };
        self.inject_add(h, &y, &inject, rows);
        let (x, inject) = self.gated_residual(k, &layer.mlp_hc, h, rows)?;
        let y = self.moe(k, &layer.moe, &x, rows)?;
        self.inject_add(h, &y, &inject, rows);
        Ok(())
    }

    /// Mixes the `hc` streams of `hyper: [rows, hc * d]` into `[rows, d]`, and
    /// for a combining site the per-stream injection weights `[rows, hc]`.
    fn gated_residual(
        &self,
        k: &dyn Kernels,
        g: &GatedRes,
        hyper: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let c = &self.cfg;
        let (d, hc, lr) = (c.hidden, c.hc, c.lowrank);
        let width = hc * d;
        let mut normed = hyper.to_vec();
        rms_norm(&mut normed, &g.norm, d, c.eps);
        let down = run(k, &g.down, &normed, rows)?;
        let dn = g.down.rows;
        let mut low = vec![0f32; rows * lr];
        for r in 0..rows {
            for j in 0..lr {
                low[r * lr + j] = silu(down[r * dn + j] / hc as f32);
            }
        }
        let up = run(k, &g.up, &low, rows)?;
        let mut mixed = vec![0f32; rows * d];
        for r in 0..rows {
            for s in 0..hc {
                let base = r * width + s * d;
                for i in 0..d {
                    mixed[r * d + i] += sigmoid(up[base + i]) * normed[base + i];
                }
            }
            for v in &mut mixed[r * d..(r + 1) * d] {
                *v /= hc as f32;
            }
        }
        let mut inject = Vec::new();
        if g.combine {
            inject = vec![0f32; rows * hc];
            for r in 0..rows {
                for s in 0..hc {
                    inject[r * hc + s] = 2.0 * sigmoid(down[r * dn + lr + s] / hc as f32);
                }
            }
        }
        Ok((mixed, inject))
    }

    fn inject_add(&self, h: &mut [f32], x: &[f32], inject: &[f32], rows: usize) {
        let (d, hc) = (self.cfg.hidden, self.cfg.hc);
        for r in 0..rows {
            for s in 0..hc {
                let w = inject[r * hc + s];
                let dst = &mut h[(r * hc + s) * d..(r * hc + s + 1) * d];
                for (o, v) in dst.iter_mut().zip(&x[r * d..(r + 1) * d]) {
                    *o += v * w;
                }
            }
        }
    }

    /// Non-traditional RoPE on the first `rope_dim` lanes of each head.
    fn rope(&self, x: &mut [f32], rows: usize, heads: usize, offset: usize) {
        let (hd, half) = (self.cfg.head_dim, self.cfg.rope_dim / 2);
        for r in 0..rows {
            let pos = (offset + r) as f32;
            for (i, f) in self.inv_freq.iter().enumerate() {
                let (s, co) = (pos * f).sin_cos();
                for h in 0..heads {
                    let base = (r * heads + h) * hd;
                    let (x1, x2) = (x[base + i], x[base + half + i]);
                    x[base + i] = x1 * co - x2 * s;
                    x[base + half + i] = x1 * s + x2 * co;
                }
            }
        }
    }

    fn attention(
        &self,
        k: &dyn Kernels,
        a: &Attn,
        ls: &mut LayerState,
        x: &[f32],
        rows: usize,
        offset: usize,
    ) -> Result<Vec<f32>, Error> {
        let c = &self.cfg;
        let (heads, kvh, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let qg = run(k, &a.q, x, rows)?;
        let mut q = vec![0f32; rows * heads * hd];
        let mut gate = vec![0f32; rows * heads * hd];
        for r in 0..rows {
            for h in 0..heads {
                let src = (r * heads + h) * 2 * hd;
                let dst = (r * heads + h) * hd;
                q[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                gate[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
            }
        }
        rms_norm(&mut q, &a.q_norm, hd, c.eps);
        let mut kk = run(k, &a.k, x, rows)?;
        rms_norm(&mut kk, &a.k_norm, hd, c.eps);
        let v = run(k, &a.v, x, rows)?;
        self.rope(&mut q, rows, heads, offset);
        self.rope(&mut kk, rows, kvh, offset);
        ls.k.extend_from_slice(&kk);
        ls.v.extend_from_slice(&v);
        let mut out = vec![0f32; rows * heads * hd];
        k.attention(
            &Attention {
                q: &q,
                k: &ls.k,
                v: &ls.v,
                rows,
                heads,
                kv_heads: kvh,
                head_dim: hd,
                offset,
                scale: 1.0 / (hd as f32).sqrt(),
            },
            &mut out,
        )?;
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        run(k, &a.o, &out, rows)
    }

    fn delta_net(
        &self,
        k: &dyn Kernels,
        g: &DeltaNet,
        ls: &mut LayerState,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, Error> {
        let c = &self.cfg;
        let lin = &c.linear;
        let (nk, nv, dk, dv, taps) = (
            lin.num_key_heads,
            lin.num_value_heads,
            lin.key_head_dim,
            lin.value_head_dim,
            lin.conv_kernel_dim,
        );
        let (key_dim, value_dim) = (nk * dk, nv * dv);
        let ch = 2 * key_dim + value_dim;
        let mixed = run(k, &g.qkv, x, rows)?;
        let z = run(k, &g.z, x, rows)?;
        let b = run(k, &g.b, x, rows)?;
        let a = run(k, &g.a, x, rows)?;

        let mut buf = std::mem::take(&mut ls.conv);
        buf.extend_from_slice(&mixed);
        let mut co = depthwise(&buf, &g.conv, ch, taps, 1, rows);
        for v in &mut co {
            *v = silu(*v);
        }
        ls.conv = buf.split_off(rows * ch);

        let mut q = vec![0f32; rows * key_dim];
        let mut kk = vec![0f32; rows * key_dim];
        let mut v = vec![0f32; rows * value_dim];
        for r in 0..rows {
            let src = &co[r * ch..(r + 1) * ch];
            q[r * key_dim..(r + 1) * key_dim].copy_from_slice(&src[..key_dim]);
            kk[r * key_dim..(r + 1) * key_dim].copy_from_slice(&src[key_dim..2 * key_dim]);
            v[r * value_dim..(r + 1) * value_dim].copy_from_slice(&src[2 * key_dim..]);
        }
        l2_norm(&mut q, dk, 1.0 / (dk as f32).sqrt());
        l2_norm(&mut kk, dk, 1.0);

        let mut beta = vec![0f32; rows * nv];
        let mut decay = vec![0f32; rows * nv];
        for r in 0..rows {
            for h in 0..nv {
                let i = r * nv + h;
                beta[i] = sigmoid(b[i]);
                decay[i] = (-g.a_log[h].exp() * softplus(a[i] + g.dt_bias[h])).exp();
            }
        }
        let mut y = vec![0f32; rows * value_dim];
        k.gdn(Gdn {
            state: &mut ls.rec,
            q: &q,
            k: &kk,
            v: &v,
            decay: &decay,
            beta: &beta,
            out: &mut y,
            tokens: rows,
            k_heads: nk,
            v_heads: nv,
            k_dim: dk,
            v_dim: dv,
        })?;
        rms_norm(&mut y, &g.norm, dv, c.eps);
        let silu_gate = c.output_gate == OutputGate::Silu;
        for (o, zv) in y.iter_mut().zip(&z) {
            *o *= if silu_gate { silu(*zv) } else { sigmoid(*zv) };
        }
        run(k, &g.out, &y, rows)
    }

    fn moe(&self, k: &dyn Kernels, m: &Moe, x: &[f32], rows: usize) -> Result<Vec<f32>, Error> {
        let c = &self.cfg;
        let (d, ne, top) = (c.hidden, c.n_experts, c.top_k);
        let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        let mut logits = vec![0f32; ne];
        let mut order: Vec<usize> = (0..ne).collect();
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            for (e, l) in logits.iter_mut().enumerate() {
                *l = dot(&m.router[e * d..(e + 1) * d], xr);
            }
            order.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]).then(i.cmp(&j)));
            let max = logits[order[0]];
            let sum: f32 = order[..top].iter().map(|&e| (logits[e] - max).exp()).sum();
            for &e in &order[..top] {
                groups[e].push((r, (logits[e] - max).exp() / sum));
            }
        }
        let mut acc = vec![0f32; rows * d];
        for (e, members) in groups.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let n = members.len();
            let mut xe = Vec::with_capacity(n * d);
            for &(r, _) in members {
                xe.extend_from_slice(&x[r * d..(r + 1) * d]);
            }
            let gate = run(k, &m.gate[e], &xe, n)?;
            let mut mid = run(k, &m.up[e], &xe, n)?;
            for (u, g) in mid.iter_mut().zip(&gate) {
                *u *= silu(*g);
            }
            let ye = run(k, &m.down[e], &mid, n)?;
            for (i, &(r, w)) in members.iter().enumerate() {
                for (o, v) in acc[r * d..(r + 1) * d]
                    .iter_mut()
                    .zip(&ye[i * d..(i + 1) * d])
                {
                    *o += w * v;
                }
            }
        }
        let sg = run(k, &m.sh_gate, x, rows)?;
        let mut mid = run(k, &m.sh_up, x, rows)?;
        for (u, g) in mid.iter_mut().zip(&sg) {
            *u *= silu(*g);
        }
        let shared = run(k, &m.sh_down, &mid, rows)?;
        let gate = run(k, &m.sh_g, x, rows)?;
        for r in 0..rows {
            let w = sigmoid(gate[r]);
            for i in 0..d {
                acc[r * d + i] += w * shared[r * d + i];
            }
        }
        Ok(acc)
    }

    /// The per-layer n-gram embedding site: `hidden: [rows, hc * d]` in,
    /// the residual to add out.
    fn ple(
        &self,
        k: &dyn Kernels,
        p: &Ple,
        ls: &mut LayerState,
        hidden: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>, Error> {
        let c = &self.cfg;
        let (d, hc, rows) = (c.hidden, c.hc, ids.len());
        let width = hc * d;
        let ng = &p.cfg.ngram;
        let (n, hpn, hd) = (ng.size, ng.heads_per_ngram, ng.head_dim);
        let heads = (n - 1) * hpn;
        let eos = ng.eos as i64;

        let mut hist: Vec<i64> = ls.ple_prev.iter().map(|&t| t as i64).collect();
        hist.extend(ids.iter().map(|&t| t as i64));
        let mut emb = vec![0f32; rows * heads * hd];
        let mut toks = vec![0i64; n];
        for t in 0..rows {
            toks[0] = hist[n - 1 + t];
            if n > 1 {
                toks[1] = hist[n - 2 + t];
            }
            for s in 2..n {
                toks[s] = if toks[s - 1] == eos {
                    eos
                } else {
                    hist[n - 1 - s + t]
                };
            }
            let mut mixed = toks[0].wrapping_mul(ng.multipliers[0]);
            for s in 1..n {
                mixed ^= toks[s].wrapping_mul(ng.multipliers[s]);
                for j in 0..hpn {
                    let head = (s - 1) * hpn + j;
                    let row = mixed.rem_euclid(ng.vocab_sizes[head] as i64) as usize;
                    let dst = (t * heads + head) * hd;
                    dequant_row(&p.tables[head], row, &mut emb[dst..dst + hd]);
                }
            }
        }
        ls.ple_prev = hist[hist.len() - (n - 1)..]
            .iter()
            .map(|&t| t as u32)
            .collect();

        let mut key = run(k, &p.key, &emb, rows)?;
        rms_norm(&mut key, &p.norm_key, d, c.eps);
        let value = run(k, &p.value, &emb, rows)?;
        let mut query = hidden.to_vec();
        rms_norm(&mut query, &p.norm_query, d, c.eps);
        let mut gated = vec![0f32; rows * width];
        let inv = 1.0 / (d as f32).sqrt();
        for r in 0..rows {
            for s in 0..hc {
                let base = r * width + s * d;
                let g = dot(&key[base..base + d], &query[base..base + d]) * inv;
                let g = sigmoid(g.abs().max(1e-6).sqrt() * sign(g));
                for i in 0..d {
                    gated[base + i] = g * value[r * d + i];
                }
            }
        }
        let mut normed = gated.clone();
        rms_norm(&mut normed, &p.norm_conv, d, c.eps);
        let mut full = std::mem::take(&mut ls.ple_conv);
        full.extend_from_slice(&normed);
        let conv = depthwise(&full, &p.conv, width, p.cfg.conv_kernel, n, rows);
        ls.ple_conv = full.split_off(full.len() - p.cfg.state_len * width);
        for (o, cv) in gated.iter_mut().zip(&conv) {
            *o += silu(*cv);
        }
        Ok(gated)
    }
}

fn load_ple(ld: &mut Loader<'_>, p: &str, site: &PleConfig, c: &Qwen4Config) -> Result<Ple, Error> {
    let ng = &site.ngram;
    let heads = (ng.size - 1) * ng.heads_per_ngram;
    if ng.size < 2
        || ng.multipliers.len() != ng.size
        || ng.vocab_sizes.len() != heads
        || site.state_len != (site.conv_kernel - 1) * ng.size
    {
        return Err(Error::InvalidConfig(format!(
            "inconsistent n-gram config on layer {}",
            site.layer
        )));
    }
    let base = format!("{p}.ple");
    let mut tables = Vec::with_capacity(heads);
    for h in 0..heads {
        let t = ld.linear(&format!("{base}.ple_embedding.ngram_embedding.{h}"))?;
        if t.rows != ng.vocab_sizes[h] || t.cols != ng.head_dim {
            return Err(Error::InvalidConfig(format!(
                "{base} table {h}: [{}, {}], the config gives [{}, {}]",
                t.rows, t.cols, ng.vocab_sizes[h], ng.head_dim
            )));
        }
        tables.push(t);
    }
    let width = c.hc * c.hidden;
    Ok(Ple {
        cfg: site.clone(),
        tables,
        key: ld.linear(&format!("{base}.key_proj"))?,
        value: ld.linear(&format!("{base}.value_proj"))?,
        norm_key: ld.floats(&format!("{base}.norm_key.weight"))?,
        norm_query: ld.floats(&format!("{base}.norm_query.weight"))?,
        norm_conv: ld.floats(&format!("{base}.norm_conv.weight"))?,
        conv: ld.conv(&format!("{base}.conv1d.weight"), width, site.conv_kernel)?,
    })
}
