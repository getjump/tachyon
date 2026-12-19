//! Qwen4 (qwen4_exp) text forward over a [`Device`], single sequence.
//! Follows the reference op for op: hyper-connection streams with gated
//! residuals, GatedDeltaNet, gated full attention with partial RoPE, top-k
//! MoE with a gated shared expert, and the n-gram PLE site. QSA sparse
//! attention is not ported: attention is dense at every length.
//!
//! The token embedding and the n-gram tables stay in the host mapping: a step
//! gathers its rows there and uploads them. Everything else lives on the
//! device, and a step reads back only the logits.

use std::ops::Range;

use tachyon_core::Error;
use tachyon_core::config::{LayerType, LinearAttnConfig};
use tachyon_model::qwen4::config::{OutputGate, PleConfig, Qwen4Config};

use crate::device::{Act, AttnShape, ConvShape, Device, ExpertBank, GdnShape};
use crate::kernels::{Linear, QuantWeights, Weights};
use crate::prefetch;
use crate::weights::{Access, advise};

/// The id of a weight read only on the host (the token embedding, the n-gram
/// tables): it never reaches a device or kernel set.
const HOST_ONLY: usize = usize::MAX;
use crate::reference::dequant_row;
use crate::weights::{Checkpoint, Tensor};

/// A device weight with its shape.
pub(crate) struct Lin<W> {
    rows: usize,
    cols: usize,
    pub(crate) w: W,
}

struct GatedRes<D: Device> {
    norm: D::Buf,
    down: Lin<D::Weight>,
    up: Lin<D::Weight>,
    combine: bool,
}

pub(crate) struct Attn<D: Device> {
    q: Lin<D::Weight>,
    k: Lin<D::Weight>,
    v: Lin<D::Weight>,
    o: Lin<D::Weight>,
    q_norm: D::Buf,
    k_norm: D::Buf,
}

pub(crate) struct DeltaNet<D: Device> {
    qkv: Lin<D::Weight>,
    z: Lin<D::Weight>,
    b: Lin<D::Weight>,
    a: Lin<D::Weight>,
    out: Lin<D::Weight>,
    conv: D::Buf,
    a_log: D::Buf,
    dt_bias: D::Buf,
    norm: D::Buf,
}

pub(crate) enum Mixer<D: Device> {
    Attn(Attn<D>),
    DeltaNet(DeltaNet<D>),
}

struct Moe<D: Device> {
    experts: D::Experts,
    sh_gate: Lin<D::Weight>,
    sh_up: Lin<D::Weight>,
    sh_down: Lin<D::Weight>,
    sh_g: Lin<D::Weight>,
}

struct Ple<D: Device> {
    cfg: PleConfig,
    /// Host tables: a step reads a few rows of each.
    tables: Vec<Linear>,
    key: Lin<D::Weight>,
    value: Lin<D::Weight>,
    norm_key: D::Buf,
    norm_query: D::Buf,
    norm_conv: D::Buf,
    conv: D::Buf,
}

struct Layer<D: Device> {
    mixer: Mixer<D>,
    moe: Moe<D>,
    attn_hc: GatedRes<D>,
    mlp_hc: GatedRes<D>,
    ple: Option<Ple<D>>,
}

#[derive(Clone)]
pub(crate) enum MixerState<B> {
    Attn { k: B, v: B },
    DeltaNet { conv: B, rec: B },
}

#[derive(Clone)]
struct PleState<B> {
    conv: B,
    prev: Vec<u32>,
}

#[derive(Clone)]
struct LayerState<B> {
    mixer: MixerState<B>,
    ple: Option<PleState<B>>,
}

/// One sequence's KV cache and recurrent states, on the device.
#[derive(Clone)]
pub(crate) struct State<B> {
    layers: Vec<LayerState<B>>,
    pub(crate) len: usize,
}

impl<B> State<B> {
    /// A state of plain mixer layers, without PLE sites.
    pub(crate) fn of_mixers(mixers: Vec<MixerState<B>>) -> Self {
        let layers = mixers
            .into_iter()
            .map(|mixer| LayerState { mixer, ple: None })
            .collect();
        Self { layers, len: 0 }
    }

    pub(crate) fn mixers_mut(&mut self) -> impl Iterator<Item = &mut MixerState<B>> {
        self.layers.iter_mut().map(|l| &mut l.mixer)
    }

    /// Bytes the device holds for this sequence, at 4 bytes a value.
    pub(crate) fn bytes(&self, len: impl Fn(&B) -> usize) -> usize {
        let mut values = 0;
        for l in &self.layers {
            values += match &l.mixer {
                MixerState::Attn { k, v } => len(k) + len(v),
                MixerState::DeltaNet { conv, rec } => len(conv) + len(rec),
            };
            if let Some(p) = &l.ple {
                values += len(&p.conv);
            }
        }
        values * 4
    }
}

pub(crate) struct Loader<'a, D: Device> {
    ck: &'a Checkpoint,
    dev: &'a mut D,
    group: usize,
    next_id: usize,
    /// Copy the linears every step reads into process memory.
    resident: bool,
}

impl<'a, D: Device> Loader<'a, D> {
    pub(crate) fn new(ck: &'a Checkpoint, dev: &'a mut D, group: usize) -> Self {
        Self {
            ck,
            dev,
            group,
            next_id: 0,
            resident: prefetch::resident(),
        }
    }

    /// Linear layers prepared so far.
    pub(crate) fn linears(&self) -> usize {
        self.next_id
    }

    pub(crate) fn resident(&self) -> bool {
        self.resident
    }

    pub(crate) fn device(&mut self) -> &mut D {
        self.dev
    }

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
        if self.group == 0 {
            return Err(bad("group size 0".into()));
        }
        let (rows, words, groups) = (w.shape[0], w.shape[1], s.shape[1]);
        let cols = groups
            .checked_mul(self.group)
            .ok_or_else(|| bad(format!("{groups} groups of {} overflow usize", self.group)))?;
        if cols == 0 {
            return Err(bad(format!(
                "zero input columns: {groups} groups of {}",
                self.group
            )));
        }
        let packed_bits = words
            .checked_mul(32)
            .ok_or_else(|| bad(format!("{words} packed words overflow usize")))?;
        let bits = packed_bits / cols;
        let unpacked = bits
            .checked_mul(cols)
            .ok_or_else(|| bad(format!("{bits} bits per {cols} inputs overflow usize")))?;
        if unpacked != packed_bits || !matches!(bits, 2 | 4 | 8) {
            return Err(bad(format!(
                "{words} packed words per row for {cols} inputs (group {}): unsupported bit width",
                self.group
            )));
        }
        Ok(self.describe(
            rows,
            cols,
            Weights::Quantized(QuantWeights {
                bits: bits as u32,
                group: self.group,
                packed: w.bytes.clone(),
                scales: s.floats()?,
                biases: b.floats()?,
            }),
        ))
    }

    fn describe(&mut self, rows: usize, cols: usize, weights: Weights) -> Linear {
        Linear {
            id: HOST_ONLY,
            rows,
            cols,
            weights,
        }
    }

    fn next_id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id - 1
    }

    /// A linear layer as the checkpoint maps it, for host use.
    pub(crate) fn host(&mut self, prefix: &str) -> Result<Linear, Error> {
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
        Ok(self.describe(w.shape[0], w.shape[1], Weights::Dense(floats)))
    }

    pub(crate) fn prepare(&mut self, mut l: Linear) -> Result<Lin<D::Weight>, Error> {
        l.id = self.next_id();
        Ok(Lin {
            rows: l.rows,
            cols: l.cols,
            w: self.dev.weight(l)?,
        })
    }

    /// A linear every step reads; the routed experts and host tables load
    /// elsewhere.
    pub(crate) fn linear(&mut self, prefix: &str) -> Result<Lin<D::Weight>, Error> {
        let mut l = self.host(prefix)?;
        if self.resident {
            l = l
                .resident()
                .map_err(|e| Error::Io(format!("{prefix}: copy into memory: {e}")))?;
        }
        self.prepare(l)
    }

    fn experts(
        &mut self,
        prefix: &str,
        n: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<Linear>, Error> {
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
            .map(|e| {
                let we = w.select(e)?;
                let l = self.quantized(&we, &s.select(e)?, &b.select(e)?)?;
                if l.rows != rows || l.cols != cols {
                    return Err(Error::InvalidConfig(format!(
                        "{}: [{}, {}], expected [{rows}, {cols}]",
                        we.name, l.rows, l.cols
                    )));
                }
                Ok(l)
            })
            .collect()
    }

    pub(crate) fn vector(&mut self, name: &str) -> Result<D::Buf, Error> {
        let v = self.ck.get(name)?.to_f32()?;
        self.dev.upload(&v)
    }

    /// A norm or bias vector that must hold exactly `len` values.
    pub(crate) fn vector_len(&mut self, name: &str, len: usize) -> Result<D::Buf, Error> {
        let t = self.ck.get(name)?;
        check_values(&t, len)?;
        self.dev.upload(&t.to_f32()?)
    }

    /// Checks that `name` holds exactly `want` values without reading them.
    pub(crate) fn expect_values(&self, name: &str, want: usize) -> Result<(), Error> {
        check_values(&self.ck.get(name)?, want)
    }

    /// A host-resident table of at least `min_rows` rows of `cols` inputs.
    pub(crate) fn table(
        &mut self,
        name: &str,
        min_rows: usize,
        cols: usize,
    ) -> Result<Linear, Error> {
        let l = self.host(name)?;
        if l.rows < min_rows || l.cols != cols {
            return Err(Error::InvalidConfig(format!(
                "{name}.weight: [{}, {}], expected at least {min_rows} rows of {cols}",
                l.rows, l.cols
            )));
        }
        Ok(l)
    }

    /// [`Self::linear`] with its shape checked against the model's geometry.
    fn linear_shaped(
        &mut self,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Lin<D::Weight>, Error> {
        let l = self.linear(prefix)?;
        if l.rows != rows || l.cols != cols {
            return Err(Error::InvalidConfig(format!(
                "{prefix}.weight: [{}, {}], expected [{rows}, {cols}]",
                l.rows, l.cols
            )));
        }
        Ok(l)
    }

    /// A prepared linear that must have at least `min_rows` rows of `cols`
    /// inputs: the output head.
    fn output_head(
        &mut self,
        prefix: &str,
        min_rows: usize,
        cols: usize,
    ) -> Result<Lin<D::Weight>, Error> {
        let l = self.linear(prefix)?;
        if l.rows < min_rows || l.cols != cols {
            return Err(Error::InvalidConfig(format!(
                "{prefix}.weight: [{}, {}], expected at least {min_rows} rows of {cols}",
                l.rows, l.cols
            )));
        }
        Ok(l)
    }

    pub(crate) fn conv(
        &mut self,
        name: &str,
        channels: usize,
        taps: usize,
    ) -> Result<D::Buf, Error> {
        let t = self.ck.get(name)?;
        let want = channels.checked_mul(taps).ok_or_else(|| {
            Error::InvalidConfig(format!(
                "{name}: {channels} channels x {taps} taps overflow usize"
            ))
        })?;
        if t.numel() != want || t.shape.first() != Some(&channels) {
            return Err(Error::InvalidConfig(format!(
                "{name}: shape {:?}, expected [{channels}, {taps}, 1]",
                t.shape
            )));
        }
        self.dev.upload(&t.to_f32()?)
    }

    fn gated(
        &mut self,
        prefix: &str,
        combine: bool,
        c: &Qwen4Config,
    ) -> Result<GatedRes<D>, Error> {
        let width = hyper_width(c)?;
        let g = GatedRes {
            norm: self.vector_len(&format!("{prefix}.hc_norm.weight"), width)?,
            down: self.linear(&format!("{prefix}.input_mix_weight_down"))?,
            up: self.linear(&format!("{prefix}.input_mix_weight_up"))?,
            combine,
        };
        let want = c
            .lowrank
            .checked_add(if combine { c.hc } else { 0 })
            .ok_or_else(|| {
                Error::InvalidConfig(format!("{prefix}: lowrank + hc overflows usize"))
            })?;
        if g.down.rows != want
            || g.down.cols != width
            || g.up.cols != c.lowrank
            || g.up.rows != width
        {
            return Err(Error::InvalidConfig(format!(
                "{prefix}.input_mix_weight_down [{}, {}] and {prefix}.input_mix_weight_up [{}, {}] do not match lowrank {} hc {} hidden {}",
                g.down.rows, g.down.cols, g.up.rows, g.up.cols, c.lowrank, c.hc, c.hidden
            )));
        }
        Ok(g)
    }

    fn moe(&mut self, m: &str, layer: usize, c: &Qwen4Config) -> Result<Moe<D>, Error> {
        let router = self.ck.get(&format!("{m}.gate.weight"))?.to_f32()?;
        let router_len = c.n_experts.checked_mul(c.hidden).ok_or_else(|| {
            Error::InvalidConfig(format!(
                "{m}.gate.weight: {} experts x {} overflows usize",
                c.n_experts, c.hidden
            ))
        })?;
        if router.len() != router_len {
            return Err(Error::InvalidConfig(format!(
                "{m}.gate.weight: {} values for {} experts x {}",
                router.len(),
                c.n_experts,
                c.hidden
            )));
        }
        let mut bank = ExpertBank {
            layer,
            router,
            gate: self.experts(
                &format!("{m}.switch_mlp.gate_proj"),
                c.n_experts,
                c.moe_hidden,
                c.hidden,
            )?,
            up: self.experts(
                &format!("{m}.switch_mlp.up_proj"),
                c.n_experts,
                c.moe_hidden,
                c.hidden,
            )?,
            down: self.experts(
                &format!("{m}.switch_mlp.down_proj"),
                c.n_experts,
                c.hidden,
                c.moe_hidden,
            )?,
            top_k: c.top_k,
        };
        for w in bank
            .gate
            .iter_mut()
            .chain(&mut bank.up)
            .chain(&mut bank.down)
        {
            w.id = self.next_id();
        }
        Ok(Moe {
            experts: self.dev.experts(bank)?,
            sh_gate: self.linear_shaped(
                &format!("{m}.shared_expert.gate_proj"),
                c.shared_hidden,
                c.hidden,
            )?,
            sh_up: self.linear_shaped(
                &format!("{m}.shared_expert.up_proj"),
                c.shared_hidden,
                c.hidden,
            )?,
            sh_down: self.linear_shaped(
                &format!("{m}.shared_expert.down_proj"),
                c.hidden,
                c.shared_hidden,
            )?,
            sh_g: self.linear_shaped(&format!("{m}.shared_expert_gate"), 1, c.hidden)?,
        })
    }
}

/// Values in one token's hyper-connection streams: `hc_count * hidden_size`.
fn hyper_width(c: &Qwen4Config) -> Result<usize, Error> {
    c.hc.checked_mul(c.hidden).ok_or_else(|| {
        Error::InvalidConfig(format!(
            "hc_count {} * hidden_size {} overflows usize",
            c.hc, c.hidden
        ))
    })
}

/// `t` must hold exactly `want` values, with no product overflow.
fn check_values(t: &Tensor, want: usize) -> Result<(), Error> {
    let got = t
        .shape
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d as u64));
    if got != Some(want as u64) {
        return Err(Error::InvalidConfig(format!(
            "{}: shape {:?}, expected {want} values",
            t.name, t.shape
        )));
    }
    Ok(())
}

pub(crate) fn parts<B, const N: usize>(v: Vec<B>) -> Result<[B; N], Error> {
    v.try_into().map_err(|v: Vec<B>| {
        Error::InvalidConfig(format!("device split returned {} parts, not {N}", v.len()))
    })
}

/// The layers `span` of a checkpoint, with the embedding when the span starts
/// at 0 and the output head when it ends at the last layer.
pub(crate) struct Model<D: Device> {
    pub(crate) cfg: Qwen4Config,
    /// Host table: a step reads one row per token.
    embed: Option<Linear>,
    lm_head: Option<Lin<D::Weight>>,
    mixer: Option<GatedRes<D>>,
    layers: Vec<Layer<D>>,
    #[cfg_attr(not(feature = "mesh"), allow(dead_code))]
    pub(crate) span: Range<usize>,
    inv_freq: D::Buf,
    /// Linear layers on the device, experts counted one by one.
    pub(crate) linears: usize,
    /// The linears were copied into process memory: nothing to read ahead
    /// but the experts.
    resident: bool,
}

impl<D: Device> Model<D> {
    pub(crate) fn load(ck: &Checkpoint, cfg: Qwen4Config, dev: &mut D) -> Result<Self, Error> {
        let n = cfg.n_layers;
        Self::load_span(ck, cfg, dev, 0..n)
    }

    pub(crate) fn load_span(
        ck: &Checkpoint,
        cfg: Qwen4Config,
        dev: &mut D,
        span: Range<usize>,
    ) -> Result<Self, Error> {
        let c = &cfg;
        if span.start >= span.end || span.end > c.n_layers {
            return Err(Error::InvalidConfig(format!(
                "layers {}..{} are not inside 0..{}",
                span.start, span.end, c.n_layers
            )));
        }
        let (first, last) = (span.start == 0, span.end == c.n_layers);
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
        let mut ld = Loader::new(ck, dev, c.quant.group_size);
        let own_head = ck.has("lm_head.weight");
        let embed = if first || (last && !own_head) {
            Some(ld.table("model.embed_tokens", c.vocab, c.hidden)?)
        } else {
            None
        };
        let lm_head = match (&embed, last) {
            (_, false) => None,
            _ if own_head => Some(ld.output_head("lm_head", c.vocab, c.hidden)?),
            (Some(e), true) if c.tie_word_embeddings => Some(ld.prepare(e.clone())?),
            _ => return Err(Error::InvalidConfig("checkpoint has no lm_head".into())),
        };
        let embed = if first { embed } else { None };
        if own_head
            && prefetch::enabled()
            && let Some(e) = &embed
        {
            // One row a token. Tied, the same bytes are the dense head.
            advise(&e.ranges(), Access::Random);
        }
        let mixer = if last {
            Some(ld.gated("model.hyper_connection_mixer", false, c)?)
        } else {
            None
        };

        let lin = &c.linear;
        let mut layers = Vec::with_capacity(span.len());
        for i in span.clone() {
            let p = format!("model.layers.{i}");
            let kind = c.layer_types[i];
            let mixer = load_mixer(&mut ld, &p, kind, lin)?;
            if kind == LayerType::FullAttention {
                // `load_mixer` also serves Qwen3.5, which has no head width to
                // give it: the per-head norm lengths are checked here.
                let a = format!("{p}.self_attn");
                ld.expect_values(&format!("{a}.q_norm.weight"), c.head_dim)?;
                ld.expect_values(&format!("{a}.k_norm.weight"), c.head_dim)?;
            }
            let moe = ld.moe(&format!("{p}.mlp"), i, c)?;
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

        let inv_freq = ld.dev.upload(&inv_freq(c.rope_theta, c.rope_dim))?;
        let linears = ld.next_id;
        let resident = ld.resident;
        Ok(Self {
            cfg,
            embed,
            lm_head,
            mixer,
            layers,
            span,
            inv_freq,
            linears,
            resident,
        })
    }

    pub(crate) fn new_state(&self, dev: &D) -> Result<State<D::Buf>, Error> {
        let c = &self.cfg;
        let width = hyper_width(c)?;
        let zeros = |n: usize| dev.upload(&vec![0.0; n]);
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mixer = l.mixer.new_state(dev, &c.linear)?;
            let ple = match &l.ple {
                Some(p) => {
                    let conv = p.cfg.state_len.checked_mul(width).ok_or_else(|| {
                        Error::InvalidConfig(format!(
                            "ple state {} * hyper width {width} overflows usize",
                            p.cfg.state_len
                        ))
                    })?;
                    Some(PleState {
                        conv: zeros(conv)?,
                        prev: vec![p.cfg.ngram.eos; p.cfg.ngram.size - 1],
                    })
                }
                None => None,
            };
            layers.push(LayerState { mixer, ple });
        }
        Ok(State { layers, len: 0 })
    }

    /// Runs `ids` after the state's tokens; returns the next-token logits of
    /// the last row when `want_logits`.
    pub(crate) fn forward(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let mut h = dev.upload(&self.embed_rows(ids)?)?;
        self.run_layers(dev, st, &mut h, ids, want_logits)?;
        if !want_logits {
            dev.sync()?;
            return Ok(None);
        }
        let width = self.cfg.hc * self.cfg.hidden;
        let last = dev.slice(&h, (ids.len() - 1) * width, width)?;
        Ok(Some(self.head(dev, &last)?))
    }

    /// The embedding of `ids` tiled over the hyper streams: `[rows, hc * d]`.
    pub(crate) fn embed_rows(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let Some(embed) = &self.embed else {
            return Err(Error::InvalidConfig(
                "this span does not start at layer 0".into(),
            ));
        };
        let (d, hc) = (self.cfg.hidden, self.cfg.hc);
        let width = hc * d;
        let mut streams = vec![0f32; ids.len() * width];
        let mut row = vec![0f32; d];
        for (s, &t) in ids.iter().enumerate() {
            dequant_row(embed, t as usize, &mut row);
            for j in 0..hc {
                streams[s * width + j * d..s * width + (j + 1) * d].copy_from_slice(&row);
            }
        }
        Ok(streams)
    }

    /// Runs this span's layers on the hyper streams `h` of `ids`, after the
    /// state's tokens, and advances the state. `head`: the step reads the
    /// head next (read ahead with the last layers).
    pub(crate) fn run_layers(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        h: &mut D::Buf,
        ids: &[u32],
        head: bool,
    ) -> Result<(), Error> {
        let offset = st.len;
        self.prefetch(dev, 0, head);
        self.prefetch(dev, 1, head);
        for (i, (layer, ls)) in self.layers.iter().zip(st.layers.iter_mut()).enumerate() {
            self.prefetch(dev, i + 2, head);
            self.layer(dev, layer, ls, h, ids, offset)?;
        }
        st.len += ids.len();
        Ok(())
    }

    /// Next-token logits from one row of hyper streams `[hc * d]`.
    pub(crate) fn head(&self, dev: &D, hyper: &D::Buf) -> Result<Vec<f32>, Error> {
        let (Some(mixer), Some(lm_head)) = (&self.mixer, &self.lm_head) else {
            return Err(Error::InvalidConfig(
                "this span does not end at the last layer".into(),
            ));
        };
        let (x, _) = self.gated_residual(dev, mixer, hyper, 1)?;
        let logits = dev.linear(&lm_head.w, &x, 1)?;
        dev.download(&logits)
    }

    /// Hints the weights of stage `stage` of this span: its layers `0..n`,
    /// then the head (`n`) when the step reads it. The routed experts are not
    /// known ahead; the device hints them after routing.
    fn prefetch(&self, dev: &D, stage: usize, head: bool) {
        if self.resident {
            return;
        }
        let n = self.layers.len();
        if stage < n {
            let l = &self.layers[stage];
            let mut w = Vec::with_capacity(16);
            if let Some(p) = &l.ple {
                w.extend([&p.key.w, &p.value.w]);
            }
            w.extend([&l.attn_hc.down.w, &l.attn_hc.up.w]);
            w.extend(l.mixer.weights());
            w.extend([&l.mlp_hc.down.w, &l.mlp_hc.up.w]);
            let m = &l.moe;
            w.extend([&m.sh_gate.w, &m.sh_up.w, &m.sh_down.w, &m.sh_g.w]);
            dev.prefetch(&w);
        } else if stage == n
            && head
            && let (Some(mixer), Some(lm_head)) = (&self.mixer, &self.lm_head)
        {
            dev.prefetch(&[&mixer.down.w, &mixer.up.w, &lm_head.w]);
        }
    }

    fn layer(
        &self,
        dev: &D,
        layer: &Layer<D>,
        ls: &mut LayerState<D::Buf>,
        h: &mut D::Buf,
        ids: &[u32],
        offset: usize,
    ) -> Result<(), Error> {
        let (rows, hc, d) = (ids.len(), self.cfg.hc, self.cfg.hidden);
        if let (Some(p), Some(ps)) = (&layer.ple, ls.ple.as_mut()) {
            let add = self.ple(dev, p, ps, h, ids)?;
            dev.add(h, &add)?;
        }
        let (x, inject) = self.gated_residual(dev, &layer.attn_hc, h, rows)?;
        let y = match (&layer.mixer, &mut ls.mixer) {
            (Mixer::Attn(a), MixerState::Attn { k, v }) => {
                self.attention(dev, a, k, v, &x, rows, offset)?
            }
            (Mixer::DeltaNet(g), MixerState::DeltaNet { conv, rec }) => {
                self.delta_net(dev, g, conv, rec, &x, rows)?
            }
            _ => return Err(Error::InvalidConfig("layer state of another kind".into())),
        };
        let inject = inject.expect("layer hyper-connections combine");
        dev.hc_inject(h, &y, &inject, rows, hc, d)?;
        let (x, inject) = self.gated_residual(dev, &layer.mlp_hc, h, rows)?;
        let y = self.moe(dev, &layer.moe, &x, rows)?;
        let inject = inject.expect("layer hyper-connections combine");
        dev.hc_inject(h, &y, &inject, rows, hc, d)?;
        Ok(())
    }

    /// Mixes the `hc` streams of `hyper: [rows, hc * d]` into `[rows, d]`, and
    /// for a combining site the per-stream injection weights `[rows, hc]`.
    fn gated_residual(
        &self,
        dev: &D,
        g: &GatedRes<D>,
        hyper: &D::Buf,
        rows: usize,
    ) -> Result<(D::Buf, Option<D::Buf>), Error> {
        let c = &self.cfg;
        let normed = dev.rms_norm(hyper, &g.norm, c.hidden, c.eps)?;
        let down = dev.linear(&g.down.w, &normed, rows)?;
        let (low, inject) = dev.hc_gates(&down, rows, c.lowrank, c.hc, g.combine)?;
        let up = dev.linear(&g.up.w, &low, rows)?;
        let mixed = dev.hc_mix(&up, &normed, rows, c.hc, c.hidden)?;
        Ok((mixed, inject))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        dev: &D,
        a: &Attn<D>,
        k_cache: &mut D::Buf,
        v_cache: &mut D::Buf,
        x: &D::Buf,
        rows: usize,
        offset: usize,
    ) -> Result<D::Buf, Error> {
        let c = &self.cfg;
        let geom = AttnGeom {
            heads: c.n_heads,
            kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            eps: c.eps,
            gated: true,
        };
        attention(
            dev,
            a,
            &geom,
            &self.inv_freq,
            k_cache,
            v_cache,
            x,
            rows,
            offset,
        )
    }

    fn delta_net(
        &self,
        dev: &D,
        g: &DeltaNet<D>,
        conv: &mut D::Buf,
        rec: &mut D::Buf,
        x: &D::Buf,
        rows: usize,
    ) -> Result<D::Buf, Error> {
        let c = &self.cfg;
        let act = if c.output_gate == OutputGate::Silu {
            Act::Silu
        } else {
            Act::Sigmoid
        };
        delta_net(dev, g, &c.linear, c.eps, act, conv, rec, x, rows)
    }

    fn moe(&self, dev: &D, m: &Moe<D>, x: &D::Buf, rows: usize) -> Result<D::Buf, Error> {
        let mut acc = dev.moe(&m.experts, x, rows)?;
        let sg = dev.linear(&m.sh_gate.w, x, rows)?;
        let mut mid = dev.linear(&m.sh_up.w, x, rows)?;
        dev.mul_act(&mut mid, &sg, Act::Silu)?;
        let shared = dev.linear(&m.sh_down.w, &mid, rows)?;
        let gate = dev.linear(&m.sh_g.w, x, rows)?;
        dev.gated_add(&mut acc, &shared, &gate, rows, self.cfg.hidden)?;
        Ok(acc)
    }

    /// The per-layer n-gram embedding site: `hidden: [rows, hc * d]` in,
    /// the residual to add out.
    fn ple(
        &self,
        dev: &D,
        p: &Ple<D>,
        ps: &mut PleState<D::Buf>,
        hidden: &D::Buf,
        ids: &[u32],
    ) -> Result<D::Buf, Error> {
        let c = &self.cfg;
        let (d, hc, rows) = (c.hidden, c.hc, ids.len());
        let ng = &p.cfg.ngram;
        let (n, hpn, hd) = (ng.size, ng.heads_per_ngram, ng.head_dim);
        let heads = (n - 1) * hpn;
        let eos = ng.eos as i64;

        let mut hist: Vec<i64> = ps.prev.iter().map(|&t| t as i64).collect();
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
        ps.prev = hist[hist.len() - (n - 1)..]
            .iter()
            .map(|&t| t as u32)
            .collect();

        let emb = dev.upload(&emb)?;
        let key = dev.linear(&p.key.w, &emb, rows)?;
        let key = dev.rms_norm(&key, &p.norm_key, d, c.eps)?;
        let value = dev.linear(&p.value.w, &emb, rows)?;
        let query = dev.rms_norm(hidden, &p.norm_query, d, c.eps)?;
        let mut gated = dev.ple_gate(&key, &query, &value, rows, hc, d)?;
        let normed = dev.rms_norm(&gated, &p.norm_conv, d, c.eps)?;
        let shape = ConvShape {
            rows,
            channels: hc * d,
            taps: p.cfg.conv_kernel,
            dilation: n,
        };
        let conv = dev.conv_silu(&mut ps.conv, &normed, &p.conv, &shape)?;
        dev.add(&mut gated, &conv)?;
        Ok(gated)
    }
}

impl<D: Device> crate::Net<D> for Model<D> {
    fn new_state(&self, dev: &D) -> Result<State<D::Buf>, Error> {
        Model::new_state(self, dev)
    }

    fn forward(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        Model::forward(self, dev, st, ids, want_logits)
    }

    fn linears(&self) -> usize {
        self.linears
    }

    fn shape(&self) -> crate::Shape {
        let c = &self.cfg;
        crate::Shape {
            family: "qwen4",
            layers: c.n_layers,
            hidden: c.hidden,
            experts: c.n_experts,
            top_k: c.top_k,
            vocab: c.vocab,
            eos: vec![c.eos],
        }
    }
}

/// `theta^(-2i / rope_dim)` for the first half of the rotated lanes.
pub(crate) fn inv_freq(theta: f32, rope_dim: usize) -> Vec<f32> {
    (0..rope_dim / 2)
        .map(|i| (theta as f64).powf(-2.0 * i as f64 / rope_dim as f64) as f32)
        .collect()
}

/// The token mixer of layer prefix `p`: gated full attention or a
/// GatedDeltaNet, as the Qwen4 and Qwen3.5 checkpoints name them.
pub(crate) fn load_mixer<D: Device>(
    ld: &mut Loader<'_, D>,
    p: &str,
    kind: LayerType,
    lin: &LinearAttnConfig,
) -> Result<Mixer<D>, Error> {
    Ok(match kind {
        LayerType::FullAttention => {
            let a = format!("{p}.self_attn");
            Mixer::Attn(Attn {
                q: ld.linear(&format!("{a}.q_proj"))?,
                k: ld.linear(&format!("{a}.k_proj"))?,
                v: ld.linear(&format!("{a}.v_proj"))?,
                o: ld.linear(&format!("{a}.o_proj"))?,
                q_norm: ld.vector(&format!("{a}.q_norm.weight"))?,
                k_norm: ld.vector(&format!("{a}.k_norm.weight"))?,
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
                    conv_dim(lin)?,
                    lin.conv_kernel_dim,
                )?,
                a_log: ld.vector_len(&format!("{a}.A_log"), lin.num_value_heads)?,
                dt_bias: ld.vector_len(&format!("{a}.dt_bias"), lin.num_value_heads)?,
                norm: ld.vector_len(&format!("{a}.norm.weight"), lin.value_head_dim)?,
            })
        }
    })
}

fn conv_dim(lin: &LinearAttnConfig) -> Result<usize, Error> {
    let key = lin
        .num_key_heads
        .checked_mul(lin.key_head_dim)
        .ok_or_else(|| {
            Error::InvalidConfig(format!(
                "{} key heads x {} key head dim overflows usize",
                lin.num_key_heads, lin.key_head_dim
            ))
        })?;
    let value = lin
        .num_value_heads
        .checked_mul(lin.value_head_dim)
        .ok_or_else(|| {
            Error::InvalidConfig(format!(
                "{} value heads x {} value head dim overflows usize",
                lin.num_value_heads, lin.value_head_dim
            ))
        })?;
    key.checked_mul(2)
        .and_then(|k| k.checked_add(value))
        .ok_or_else(|| Error::InvalidConfig("linear attention conv width overflows usize".into()))
}

impl<D: Device> Mixer<D> {
    /// An empty KV cache, or zero recurrent and convolution states.
    pub(crate) fn new_state(
        &self,
        dev: &D,
        lin: &LinearAttnConfig,
    ) -> Result<MixerState<D::Buf>, Error> {
        let zeros = |n: usize| dev.upload(&vec![0.0; n]);
        Ok(match self {
            Mixer::Attn(_) => MixerState::Attn {
                k: zeros(0)?,
                v: zeros(0)?,
            },
            Mixer::DeltaNet(_) => {
                let taps = lin.conv_kernel_dim.checked_sub(1).ok_or_else(|| {
                    Error::InvalidConfig("linear attention conv_kernel_dim = 0".into())
                })?;
                let conv = taps.checked_mul(conv_dim(lin)?).ok_or_else(|| {
                    Error::InvalidConfig("linear attention conv state overflows usize".into())
                })?;
                let rec = lin
                    .num_value_heads
                    .checked_mul(lin.value_head_dim)
                    .and_then(|n| n.checked_mul(lin.key_head_dim))
                    .ok_or_else(|| {
                        Error::InvalidConfig(
                            "linear attention recurrent state overflows usize".into(),
                        )
                    })?;
                MixerState::DeltaNet {
                    conv: zeros(conv)?,
                    rec: zeros(rec)?,
                }
            }
        })
    }

    /// The weights a step reads, for [`Device::prefetch`].
    pub(crate) fn weights(&self) -> Vec<&D::Weight> {
        match self {
            Mixer::Attn(a) => vec![&a.q.w, &a.k.w, &a.v.w, &a.o.w],
            Mixer::DeltaNet(g) => vec![&g.qkv.w, &g.z.w, &g.b.w, &g.a.w, &g.out.w],
        }
    }
}

/// Full-attention geometry.
pub(crate) struct AttnGeom {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) eps: f32,
    /// `q_proj` interleaves a sigmoid gate for the output with each head.
    pub(crate) gated: bool,
}

/// Gated full attention with per-head q/k RMSNorm and partial RoPE; appends
/// this step's keys and values to the cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention<D: Device>(
    dev: &D,
    a: &Attn<D>,
    g: &AttnGeom,
    inv_freq: &D::Buf,
    k_cache: &mut D::Buf,
    v_cache: &mut D::Buf,
    x: &D::Buf,
    rows: usize,
    offset: usize,
) -> Result<D::Buf, Error> {
    let (heads, kvh, hd) = (g.heads, g.kv_heads, g.head_dim);
    let q = dev.linear(&a.q.w, x, rows)?;
    let (q, gate) = if g.gated {
        let [q, gate] = parts(dev.split(&q, rows * heads, &[hd, hd])?)?;
        (q, Some(gate))
    } else {
        (q, None)
    };
    let mut q = dev.rms_norm(&q, &a.q_norm, hd, g.eps)?;
    let k = dev.linear(&a.k.w, x, rows)?;
    let mut k = dev.rms_norm(&k, &a.k_norm, hd, g.eps)?;
    let v = dev.linear(&a.v.w, x, rows)?;
    dev.rope(&mut q, inv_freq, rows, heads, hd, offset)?;
    dev.rope(&mut k, inv_freq, rows, kvh, hd, offset)?;
    dev.append(k_cache, &k)?;
    dev.append(v_cache, &v)?;
    let shape = AttnShape {
        rows,
        heads,
        kv_heads: kvh,
        head_dim: hd,
        offset,
        scale: 1.0 / (hd as f32).sqrt(),
        window: 0,
    };
    let mut out = dev.attention(&q, k_cache, v_cache, &shape)?;
    if let Some(gate) = gate {
        dev.mul_act(&mut out, &gate, Act::Sigmoid)?;
    }
    dev.linear(&a.o.w, &out, rows)
}

/// GatedDeltaNet: projections, causal conv, the delta rule, and the gated
/// RMSNorm (`act(z)`) before the output projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_net<D: Device>(
    dev: &D,
    g: &DeltaNet<D>,
    lin: &LinearAttnConfig,
    eps: f32,
    act: Act,
    conv: &mut D::Buf,
    rec: &mut D::Buf,
    x: &D::Buf,
    rows: usize,
) -> Result<D::Buf, Error> {
    let (nk, nv, dk, dv) = (
        lin.num_key_heads,
        lin.num_value_heads,
        lin.key_head_dim,
        lin.value_head_dim,
    );
    let (key_dim, value_dim) = (nk * dk, nv * dv);
    let mixed = dev.linear(&g.qkv.w, x, rows)?;
    let z = dev.linear(&g.z.w, x, rows)?;
    let b = dev.linear(&g.b.w, x, rows)?;
    let a = dev.linear(&g.a.w, x, rows)?;
    let shape = ConvShape {
        rows,
        channels: 2 * key_dim + value_dim,
        taps: lin.conv_kernel_dim,
        dilation: 1,
    };
    let co = dev.conv_silu(conv, &mixed, &g.conv, &shape)?;
    let [mut q, mut k, v] = parts(dev.split(&co, rows, &[key_dim, key_dim, value_dim])?)?;
    dev.l2_norm(&mut q, dk, 1.0 / (dk as f32).sqrt())?;
    dev.l2_norm(&mut k, dk, 1.0)?;
    let (beta, decay) = dev.gdn_gates(&b, &a, &g.a_log, &g.dt_bias, rows, nv)?;
    let shape = GdnShape {
        tokens: rows,
        k_heads: nk,
        v_heads: nv,
        k_dim: dk,
        v_dim: dv,
    };
    let y = dev.gdn(rec, &q, &k, &v, &decay, &beta, &shape)?;
    let mut y = dev.rms_norm(&y, &g.norm, dv, eps)?;
    dev.mul_act(&mut y, &z, act)?;
    dev.linear(&g.out.w, &y, rows)
}

fn load_ple<D: Device>(
    ld: &mut Loader<'_, D>,
    p: &str,
    site: &PleConfig,
    c: &Qwen4Config,
) -> Result<Ple<D>, Error> {
    let ng = &site.ngram;
    let heads = ng
        .size
        .saturating_sub(1)
        .checked_mul(ng.heads_per_ngram)
        .ok_or_else(|| {
            Error::InvalidConfig(format!("layer {}: n-gram heads overflow usize", site.layer))
        })?;
    let state = site
        .conv_kernel
        .checked_sub(1)
        .and_then(|k| k.checked_mul(ng.size));
    if ng.size < 2
        || site.conv_kernel == 0
        || ng.multipliers.len() != ng.size
        || ng.vocab_sizes.len() != heads
        || state != Some(site.state_len)
    {
        return Err(Error::InvalidConfig(format!(
            "inconsistent n-gram config on layer {}",
            site.layer
        )));
    }
    let base = format!("{p}.ple");
    let mut tables = Vec::with_capacity(heads);
    for h in 0..heads {
        let t = ld.host(&format!("{base}.ple_embedding.ngram_embedding.{h}"))?;
        if t.rows != ng.vocab_sizes[h] || t.cols != ng.head_dim {
            return Err(Error::InvalidConfig(format!(
                "{base} table {h}: [{}, {}], the config gives [{}, {}]",
                t.rows, t.cols, ng.vocab_sizes[h], ng.head_dim
            )));
        }
        tables.push(t);
    }
    if prefetch::enabled() {
        // A step gathers a few rows of each table.
        let ranges: Vec<_> = tables.iter().flat_map(Linear::ranges).collect();
        advise(&ranges, Access::Random);
    }
    let width = hyper_width(c)?;
    let embed = heads.checked_mul(ng.head_dim).ok_or_else(|| {
        Error::InvalidConfig(format!(
            "{base}: {heads} n-gram heads x {} overflows usize",
            ng.head_dim
        ))
    })?;
    Ok(Ple {
        cfg: site.clone(),
        tables,
        key: ld.linear_shaped(&format!("{base}.key_proj"), width, embed)?,
        value: ld.linear_shaped(&format!("{base}.value_proj"), c.hidden, embed)?,
        norm_key: ld.vector_len(&format!("{base}.norm_key.weight"), width)?,
        norm_query: ld.vector_len(&format!("{base}.norm_query.weight"), width)?,
        norm_conv: ld.vector_len(&format!("{base}.norm_conv.weight"), width)?,
        conv: ld.conv(&format!("{base}.conv1d.weight"), width, site.conv_kernel)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Host;
    use crate::kernels;
    use std::path::Path;

    /// Writes a one-shard synthetic checkpoint: `(name, dtype, shape, byte
    /// length)` per tensor, laid out back to back.
    fn checkpoint(name: &str, tensors: &[(&str, &str, &[usize], usize)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tachyon-portable-shapes-{}-{name}",
            std::process::id()
        ));
        let mut data_len = 0;
        let mut entries = Vec::with_capacity(tensors.len());
        for (tensor, dtype, shape, bytes) in tensors {
            let start = data_len;
            data_len += bytes;
            let shape: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            entries.push(format!(
                "\"{tensor}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{data_len}]}}",
                shape.join(",")
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = Vec::with_capacity(8 + header.len() + data_len);
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.resize(8 + header.len() + data_len, 0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        dir
    }

    fn with_loader<T>(dir: &Path, group: usize, f: impl FnOnce(&mut Loader<'_, Host>) -> T) -> T {
        let ck = Checkpoint::open(dir).unwrap();
        let mut host = Host::new(kernels::create("cpu").unwrap());
        let mut ld = Loader::new(&ck, &mut host, group);
        f(&mut ld)
    }

    fn error<T>(r: Result<T, Error>) -> Error {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e,
        }
    }

    #[test]
    fn rejects_zero_input_columns() {
        let dir = checkpoint(
            "zero-cols",
            &[
                ("w.weight", "U32", &[1, 1], 4),
                ("w.scales", "F32", &[1, 0], 0),
                ("w.biases", "F32", &[1, 0], 0),
            ],
        );
        let err = with_loader(&dir, 4, |ld| {
            let (w, s, b) = (
                ld.ck.get("w.weight").unwrap(),
                ld.ck.get("w.scales").unwrap(),
                ld.ck.get("w.biases").unwrap(),
            );
            error(ld.quantized(&w, &s, &b))
        });
        assert!(err.to_string().contains("w.weight"), "{err}");
        assert!(err.to_string().contains("zero input columns"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn rejects_zero_group() {
        let dir = checkpoint(
            "zero-group",
            &[
                ("w.weight", "U32", &[1, 1], 4),
                ("w.scales", "F32", &[1, 2], 8),
                ("w.biases", "F32", &[1, 2], 8),
            ],
        );
        let err = with_loader(&dir, 0, |ld| {
            let (w, s, b) = (
                ld.ck.get("w.weight").unwrap(),
                ld.ck.get("w.scales").unwrap(),
                ld.ck.get("w.biases").unwrap(),
            );
            error(ld.quantized(&w, &s, &b))
        });
        assert!(err.to_string().contains("group size 0"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn accepts_a_valid_quantized_layout() {
        let dir = checkpoint(
            "valid-quant",
            &[
                ("w.weight", "U32", &[1, 1], 4),
                ("w.scales", "F32", &[1, 2], 8),
                ("w.biases", "F32", &[1, 2], 8),
            ],
        );
        let shape = with_loader(&dir, 4, |ld| {
            let (w, s, b) = (
                ld.ck.get("w.weight").unwrap(),
                ld.ck.get("w.scales").unwrap(),
                ld.ck.get("w.biases").unwrap(),
            );
            let l = ld.quantized(&w, &s, &b).unwrap();
            (l.rows, l.cols)
        });
        assert_eq!(shape, (1, 8));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn rejects_a_short_norm() {
        let dir = checkpoint("short-norm", &[("norm.weight", "F32", &[2], 8)]);
        let err = with_loader(&dir, 64, |ld| error(ld.vector_len("norm.weight", 3)));
        assert!(err.to_string().contains("norm.weight"), "{err}");
        assert!(err.to_string().contains("expected 3 values"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn rejects_a_short_embedding() {
        let dir = checkpoint(
            "short-embed",
            &[("model.embed_tokens.weight", "F32", &[2, 8], 64)],
        );
        let err = with_loader(&dir, 64, |ld| error(ld.table("model.embed_tokens", 4, 8)));
        assert!(
            err.to_string().contains("model.embed_tokens.weight"),
            "{err}"
        );
        let shape = with_loader(&dir, 64, |ld| {
            let t = ld.table("model.embed_tokens", 2, 8).unwrap();
            (t.rows, t.cols)
        });
        assert_eq!(shape, (2, 8));
        std::fs::remove_dir_all(dir).ok();
    }
}
