//! The device seam. The model forward in [`crate::model`] is written once
//! against [`Device`]: activations, the KV cache and the recurrent states are
//! device buffers, and the only reads back to the host are the logits at the
//! end of a step. A GPU backend implements this trait; [`Host`] implements it
//! on the CPU and hands the three heavy operations to a [`Kernels`] set.
//!
//! Every operation except the weight-bound ones (`linear`, `moe`) has a
//! default body that downloads its inputs, runs the reference in
//! [`crate::reference`] and uploads the result. A new device can therefore
//! start from transfers, `linear` and `moe`, run the whole model correctly,
//! and move operations onto the device one at a time. Each default it still
//! uses costs a round trip per call, and the `append` and `attention`
//! defaults move the whole KV cache; `docs/BACKENDS.md` has the acceptance
//! rules.
//!
//! Shapes are row-major and written as `[a, b]`; "row" means one token.
//! Buffers hold f32 values as far as the trait can see; a device may store
//! them in another precision if it meets the parity bound for it.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::sync::Mutex;

use tachyon_core::Error;

use crate::kernels::ProjectionKind;
use crate::kernels::{Attention, Gdn, Kernels, Linear};
use crate::prefetch::{self, Prefetcher, Priority};
use crate::reference;
use crate::weights::{self, Access};

/// The activation applied to a gate before it multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Sigmoid,
    Silu,
}

/// The routed experts of one MoE layer as the checkpoint holds them.
pub struct ExpertBank {
    /// The layer's index in the checkpoint, for routing traces.
    pub layer: usize,
    /// `[experts, hidden]`.
    pub router: Vec<f32>,
    /// One linear per expert: `gate` and `up` are `[inter, hidden]`, `down`
    /// is `[hidden, inter]`.
    pub gate: Vec<Linear>,
    pub up: Vec<Linear>,
    pub down: Vec<Linear>,
    /// Experts per token. Their weights are the softmax of the router logits
    /// over the chosen ones.
    pub top_k: usize,
}

impl ExpertBank {
    pub fn experts(&self) -> usize {
        self.gate.len()
    }

    pub fn hidden(&self) -> usize {
        self.router.len() / self.gate.len().max(1)
    }
}

/// Causal attention over the cache. The cache holds at least `offset + rows`
/// positions; positions past that are not read.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Absolute position of row 0; row `r` attends to positions `0..=offset + r`.
    pub offset: usize,
    pub scale: f32,
}

/// The gated delta rule; see [`Gdn`] for the recurrence.
#[derive(Clone, Copy, Debug)]
pub struct GdnShape {
    pub tokens: usize,
    pub k_heads: usize,
    /// GGUF cycles through all key heads before reusing one.
    pub cyclic_heads: bool,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
}

/// A depthwise causal convolution that carries its last inputs as state.
#[derive(Clone, Copy, Debug)]
pub struct ConvShape {
    pub rows: usize,
    pub channels: usize,
    pub taps: usize,
    /// Output row `t` reads input rows `t + j * dilation` of state ++ input,
    /// so the state holds `(taps - 1) * dilation` rows.
    pub dilation: usize,
}

impl ConvShape {
    /// Values in the carried state.
    pub fn state_len(&self) -> usize {
        (self.taps - 1) * self.dilation * self.channels
    }
}

pub trait Device: Send {
    /// An f32 array on the device. A zero-length buffer is valid: the KV
    /// cache starts empty.
    type Buf: Send;
    /// A linear layer's weights, prepared at load.
    type Weight: Send;
    /// One layer's [`ExpertBank`], prepared at load.
    type Experts: Send;

    /// The backend name, as `--backend` takes it.
    fn name(&self) -> &str;

    /// Run two projections in one submission if supported.
    fn projection_pair(
        &self,
        _first: &Self::Weight,
        _second: &Self::Weight,
        _input: &Self::Buf,
        _kind: ProjectionKind,
    ) -> crate::kernels::PairOutput<Self::Buf> {
        Ok(None)
    }

    /// Pack compatible GGUF projections at load to save a dispatch per step.
    fn pack_projections(&self) -> bool {
        false
    }

    /// What it runs on, for logs and the MCP `runtime_stats` tool.
    fn device(&self) -> String;

    fn upload(&self, data: &[f32]) -> Result<Self::Buf, Error>;

    fn download(&self, buf: &Self::Buf) -> Result<Vec<f32>, Error>;

    /// Values in `buf`: its logical length, which a device that preallocates
    /// tracks apart from the capacity.
    fn len(&self, buf: &Self::Buf) -> usize;

    /// Called after a forward that returns no logits (an intermediate prefill
    /// chunk): a device that queues work waits for it here and reports its
    /// errors, so cancellation and failures land on the chunk that caused
    /// them. A step with logits ends in `download`, which waits anyway.
    fn sync(&self) -> Result<(), Error> {
        Ok(())
    }

    /// Called once per linear layer at load. `w` borrows the checkpoint
    /// mapping; upload or repack it here.
    fn weight(&mut self, w: Linear) -> Result<Self::Weight, Error>;

    /// Called once per MoE layer at load.
    fn experts(&mut self, bank: ExpertBank) -> Result<Self::Experts, Error>;

    /// A hint that `weights` run soon (the model sends each layer's weights
    /// two layers ahead): a device that reads weights in place from the
    /// mapping starts reading them now. Default: nothing, for a device that
    /// copied its weights at load.
    fn prefetch(&self, _weights: &[&Self::Weight]) {}

    /// `y[r] = W x[r]`: `x: [rows, cols]` in, `[rows, rows_of_W]` out.
    fn linear(&self, w: &Self::Weight, x: &Self::Buf, rows: usize) -> Result<Self::Buf, Error>;

    /// The routed experts: `x: [rows, hidden]` in, `sum_e p_e * expert_e(x)`
    /// out, over the `top_k` experts with the highest router logits (ties to
    /// the lower index). [`reference::moe`] is the definition.
    fn moe(&self, e: &Self::Experts, x: &Self::Buf, rows: usize) -> Result<Self::Buf, Error>;

    /// `x / rms(x) * w` per `group`-wide slice; `w` spans whole groups and
    /// repeats along `x`.
    fn rms_norm(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        group: usize,
        eps: f32,
    ) -> Result<Self::Buf, Error> {
        let mut h = self.download(x)?;
        reference::rms_norm(&mut h, &self.download(w)?, group, eps);
        self.upload(&h)
    }

    /// `x / sqrt(sum(x^2) + 1e-6) * scale` per `group`-wide slice, in place.
    fn l2_norm(&self, x: &mut Self::Buf, group: usize, scale: f32) -> Result<(), Error> {
        let mut h = self.download(x)?;
        reference::l2_norm(&mut h, group, scale);
        *x = self.upload(&h)?;
        Ok(())
    }

    /// Non-traditional RoPE on the first `2 * inv_freq.len()` lanes of each
    /// head of `x: [rows, heads, head_dim]`, in place.
    fn rope(
        &self,
        x: &mut Self::Buf,
        inv_freq: &Self::Buf,
        rows: usize,
        heads: usize,
        head_dim: usize,
        offset: usize,
    ) -> Result<(), Error> {
        let mut h = self.download(x)?;
        reference::rope(
            &mut h,
            &self.download(inv_freq)?,
            rows,
            heads,
            head_dim,
            offset,
        );
        *x = self.upload(&h)?;
        Ok(())
    }

    /// Splits every row of `x: [rows, sum(widths)]` into `[rows, widths[i]]`.
    fn split(&self, x: &Self::Buf, rows: usize, widths: &[usize]) -> Result<Vec<Self::Buf>, Error> {
        reference::split(&self.download(x)?, rows, widths)
            .iter()
            .map(|p| self.upload(p))
            .collect()
    }

    /// Values `start..start + len` of `x`.
    fn slice(&self, x: &Self::Buf, start: usize, len: usize) -> Result<Self::Buf, Error> {
        self.upload(&self.download(x)?[start..start + len])
    }

    /// `dst <- dst ++ src`.
    fn append(&self, dst: &mut Self::Buf, src: &Self::Buf) -> Result<(), Error> {
        let mut h = self.download(dst)?;
        h.extend_from_slice(&self.download(src)?);
        *dst = self.upload(&h)?;
        Ok(())
    }

    /// `dst += src`.
    fn add(&self, dst: &mut Self::Buf, src: &Self::Buf) -> Result<(), Error> {
        let mut h = self.download(dst)?;
        reference::add(&mut h, &self.download(src)?);
        *dst = self.upload(&h)?;
        Ok(())
    }

    /// `x *= act(gate)`.
    fn mul_act(&self, x: &mut Self::Buf, gate: &Self::Buf, act: Act) -> Result<(), Error> {
        let mut h = self.download(x)?;
        reference::mul_act(&mut h, &self.download(gate)?, act);
        *x = self.upload(&h)?;
        Ok(())
    }

    /// Hyper-connection gates from `down: [rows, lowrank (+ hc)]`: the
    /// low-rank input `silu(down[:, :lowrank] / hc)` and, for a combining
    /// site, the injection weights `2 * sigmoid(down[:, lowrank..] / hc)`.
    fn hc_gates(
        &self,
        down: &Self::Buf,
        rows: usize,
        lowrank: usize,
        hc: usize,
        combine: bool,
    ) -> Result<(Self::Buf, Option<Self::Buf>), Error> {
        let (low, inject) = reference::hc_gates(&self.download(down)?, rows, lowrank, hc, combine);
        Ok((
            self.upload(&low)?,
            inject.map(|i| self.upload(&i)).transpose()?,
        ))
    }

    /// Mixes the `hc` streams: `mean_s sigmoid(up[r, s]) * normed[r, s]`,
    /// `[rows, hc, d]` in, `[rows, d]` out.
    fn hc_mix(
        &self,
        up: &Self::Buf,
        normed: &Self::Buf,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<Self::Buf, Error> {
        let h = reference::hc_mix(&self.download(up)?, &self.download(normed)?, rows, hc, d);
        self.upload(&h)
    }

    /// `h[r, s] += x[r] * inject[r, s]`: `h: [rows, hc, d]`, `x: [rows, d]`,
    /// `inject: [rows, hc]`.
    fn hc_inject(
        &self,
        h: &mut Self::Buf,
        x: &Self::Buf,
        inject: &Self::Buf,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<(), Error> {
        let mut hh = self.download(h)?;
        reference::hc_inject(
            &mut hh,
            &self.download(x)?,
            &self.download(inject)?,
            rows,
            hc,
            d,
        );
        *h = self.upload(&hh)?;
        Ok(())
    }

    /// `acc[r] += sigmoid(gate[r]) * x[r]`: `acc, x: [rows, d]`, `gate: [rows]`.
    fn gated_add(
        &self,
        acc: &mut Self::Buf,
        x: &Self::Buf,
        gate: &Self::Buf,
        rows: usize,
        d: usize,
    ) -> Result<(), Error> {
        let mut h = self.download(acc)?;
        reference::gated_add(&mut h, &self.download(x)?, &self.download(gate)?, rows, d);
        *acc = self.upload(&h)?;
        Ok(())
    }

    /// `silu(conv(state ++ x))` with weights `w: [channels, taps]`; the state
    /// keeps the last `s.state_len()` values of `state ++ x`.
    fn conv_silu(
        &self,
        state: &mut Self::Buf,
        x: &Self::Buf,
        w: &Self::Buf,
        s: &ConvShape,
    ) -> Result<Self::Buf, Error> {
        let mut st = self.download(state)?;
        let y = reference::conv_silu(&mut st, &self.download(x)?, &self.download(w)?, s);
        *state = self.upload(&st)?;
        self.upload(&y)
    }

    /// GatedDeltaNet gates from `b, a: [rows, heads]`: `beta = sigmoid(b)` and
    /// `decay = exp(-exp(a_log) * softplus(a + dt_bias))`, in that order.
    fn gdn_gates(
        &self,
        b: &Self::Buf,
        a: &Self::Buf,
        a_log: &Self::Buf,
        dt_bias: &Self::Buf,
        rows: usize,
        heads: usize,
    ) -> Result<(Self::Buf, Self::Buf), Error> {
        let (beta, decay) = reference::gdn_gates(
            &self.download(b)?,
            &self.download(a)?,
            &self.download(a_log)?,
            &self.download(dt_bias)?,
            rows,
            heads,
        );
        Ok((self.upload(&beta)?, self.upload(&decay)?))
    }

    /// The gated delta rule over `s.tokens` steps, `state` updated in place;
    /// returns `[tokens, v_heads, v_dim]`. See [`Gdn`].
    #[allow(clippy::too_many_arguments)]
    fn gdn(
        &self,
        state: &mut Self::Buf,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        decay: &Self::Buf,
        beta: &Self::Buf,
        s: &GdnShape,
    ) -> Result<Self::Buf, Error> {
        let mut st = self.download(state)?;
        let v = self.download(v)?;
        let mut out = vec![0f32; v.len()];
        reference::gdn(Gdn {
            state: &mut st,
            q: &self.download(q)?,
            k: &self.download(k)?,
            v: &v,
            decay: &self.download(decay)?,
            beta: &self.download(beta)?,
            out: &mut out,
            tokens: s.tokens,
            k_heads: s.k_heads,
            cyclic_heads: s.cyclic_heads,
            v_heads: s.v_heads,
            k_dim: s.k_dim,
            v_dim: s.v_dim,
        });
        *state = self.upload(&st)?;
        self.upload(&out)
    }

    /// `q: [rows, heads, head_dim]` with RoPE applied, `k, v: [len,
    /// kv_heads, head_dim]` the whole cache; returns `[rows, heads,
    /// head_dim]`.
    fn attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        s: &AttnShape,
    ) -> Result<Self::Buf, Error> {
        let q = self.download(q)?;
        let mut out = vec![0f32; q.len()];
        reference::attention(
            &Attention {
                q: &q,
                k: &self.download(k)?,
                v: &self.download(v)?,
                rows: s.rows,
                heads: s.heads,
                kv_heads: s.kv_heads,
                head_dim: s.head_dim,
                offset: s.offset,
                scale: s.scale,
            },
            &mut out,
        );
        self.upload(&out)
    }

    /// The n-gram PLE gate: `g = signed_sqrt(key[r, s] . query[r, s] /
    /// sqrt(d))`, out `[r, s] = sigmoid(g) * value[r]`. `key, query: [rows,
    /// hc, d]`, `value: [rows, d]`.
    fn ple_gate(
        &self,
        key: &Self::Buf,
        query: &Self::Buf,
        value: &Self::Buf,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<Self::Buf, Error> {
        let h = reference::ple_gate(
            &self.download(key)?,
            &self.download(query)?,
            &self.download(value)?,
            rows,
            hc,
            d,
        );
        self.upload(&h)
    }
}

/// The host CPU as a [`Device`]: buffers are `Vec<f32>`, `linear`,
/// `attention` and `gdn` go to a [`Kernels`] set, the rest runs the reference
/// in place.
pub struct Host {
    kernels: Box<dyn Kernels>,
    /// Reads ahead what the next layers and the chosen experts need when the
    /// mapping is not all in RAM; `None` with `TACHYON_PORTABLE_PREFETCH=0`.
    prefetch: Option<Prefetcher>,
    /// `TACHYON_MOE_TRACE`: the routed ids of every layer step.
    trace: Option<Mutex<BufWriter<File>>>,
}

impl Host {
    pub fn new(kernels: Box<dyn Kernels>) -> Self {
        Self {
            kernels,
            prefetch: Prefetcher::start(prefetch::threads()),
            trace: open_trace(),
        }
    }

    fn record(&self, layer: usize, rows: usize, groups: &[Vec<(usize, f32)>]) {
        let Some(trace) = &self.trace else { return };
        let ids: Vec<u16> = groups
            .iter()
            .enumerate()
            .flat_map(|(e, g)| std::iter::repeat_n(e as u16, g.len()))
            .collect();
        let mut rec = Vec::with_capacity(12 + 2 * ids.len());
        for w in [layer as u32, rows as u32, ids.len() as u32] {
            rec.extend_from_slice(&w.to_le_bytes());
        }
        for e in ids {
            rec.extend_from_slice(&e.to_le_bytes());
        }
        if let Ok(mut t) = trace.lock() {
            let _ = t.write_all(&rec);
        }
    }

    pub fn kernels(&self) -> &dyn Kernels {
        self.kernels.as_ref()
    }

    fn run(&self, w: &Linear, x: &[f32], rows: usize) -> Result<Vec<f32>, Error> {
        let mut y = vec![0f32; rows * w.rows];
        self.kernels.linear(w, x, rows, &mut y)?;
        Ok(y)
    }
}

/// The trace format of the MLX expert cache (`TQMOETR1`), so one replay tool
/// reads both: per layer step `u32 layer, u32 rows, u32 n` and `n` routed
/// ids as `u16`, little endian.
fn open_trace() -> Option<Mutex<BufWriter<File>>> {
    let path = std::env::var_os("TACHYON_MOE_TRACE")?;
    let opened = File::create(&path).and_then(|f| {
        let mut w = BufWriter::new(f);
        w.write_all(b"TQMOETR1")?;
        Ok(w)
    });
    match opened {
        Ok(w) => Some(Mutex::new(w)),
        Err(e) => {
            eprintln!("TACHYON_MOE_TRACE: {}: {e}", path.to_string_lossy());
            None
        }
    }
}

impl Device for Host {
    fn projection_pair(
        &self,
        first: &Linear,
        second: &Linear,
        input: &Vec<f32>,
        kind: ProjectionKind,
    ) -> crate::kernels::PairOutput<Vec<f32>> {
        self.kernels.projection_pair(first, second, input, kind)
    }

    fn pack_projections(&self) -> bool {
        self.kernels.pack_projections()
    }

    type Buf = Vec<f32>;
    type Weight = Linear;
    type Experts = ExpertBank;

    fn name(&self) -> &str {
        self.kernels.name()
    }

    fn device(&self) -> String {
        self.kernels.device()
    }

    fn upload(&self, data: &[f32]) -> Result<Vec<f32>, Error> {
        Ok(data.to_vec())
    }

    fn download(&self, buf: &Vec<f32>) -> Result<Vec<f32>, Error> {
        Ok(buf.clone())
    }

    fn len(&self, buf: &Vec<f32>) -> usize {
        buf.len()
    }

    fn weight(&mut self, w: Linear) -> Result<Linear, Error> {
        self.kernels.prepare(&w)?;
        Ok(w)
    }

    fn experts(&mut self, bank: ExpertBank) -> Result<ExpertBank, Error> {
        let all = || bank.gate.iter().chain(&bank.up).chain(&bank.down);
        self.kernels.prepare_experts(&bank)?;
        if self.prefetch.is_some() {
            // A step reads a few experts of 256, each prefetched whole: a
            // fault should not also read the neighbouring experts around it.
            let ranges: Vec<_> = all()
                .filter(|w| !self.kernels.expert_resident(w.id))
                .flat_map(Linear::ranges)
                .collect();
            weights::advise(&ranges, Access::Random);
        }
        Ok(bank)
    }

    fn prefetch(&self, weights: &[&Linear]) {
        if let Some(p) = &self.prefetch {
            p.request(
                weights.iter().flat_map(|w| w.ranges()).collect(),
                Priority::Ahead,
            );
        }
    }

    fn linear(&self, w: &Linear, x: &Vec<f32>, rows: usize) -> Result<Vec<f32>, Error> {
        self.run(w, x, rows)
    }

    fn moe(&self, e: &ExpertBank, x: &Vec<f32>, rows: usize) -> Result<Vec<f32>, Error> {
        let groups = reference::route(e, x, rows);
        if let Some(p) = &self.prefetch {
            // In compute order, so the first expert's pages come first; the
            // step waits for them, so they go before anything read ahead.
            let ranges: Vec<_> = (0..groups.len())
                .filter(|&i| !groups[i].is_empty())
                .flat_map(|i| [&e.gate[i], &e.up[i], &e.down[i]])
                .filter(|w| !self.kernels.expert_resident(w.id))
                .flat_map(Linear::ranges)
                .collect();
            if !ranges.is_empty() {
                p.request(ranges, Priority::Now);
            }
        }
        self.record(e.layer, rows, &groups);
        if rows == 1
            && let Some(y) = self.kernels.routed_token(e, x, &groups)?
        {
            return Ok(y);
        }
        reference::moe_routed(e, x, rows, &groups, |jobs| self.kernels.linears(jobs))
    }

    fn rms_norm(
        &self,
        x: &Vec<f32>,
        w: &Vec<f32>,
        group: usize,
        eps: f32,
    ) -> Result<Vec<f32>, Error> {
        let mut y = x.clone();
        reference::rms_norm(&mut y, w, group, eps);
        Ok(y)
    }

    fn l2_norm(&self, x: &mut Vec<f32>, group: usize, scale: f32) -> Result<(), Error> {
        reference::l2_norm(x, group, scale);
        Ok(())
    }

    fn rope(
        &self,
        x: &mut Vec<f32>,
        inv_freq: &Vec<f32>,
        rows: usize,
        heads: usize,
        head_dim: usize,
        offset: usize,
    ) -> Result<(), Error> {
        reference::rope(x, inv_freq, rows, heads, head_dim, offset);
        Ok(())
    }

    fn split(&self, x: &Vec<f32>, rows: usize, widths: &[usize]) -> Result<Vec<Vec<f32>>, Error> {
        Ok(reference::split(x, rows, widths))
    }

    fn slice(&self, x: &Vec<f32>, start: usize, len: usize) -> Result<Vec<f32>, Error> {
        Ok(x[start..start + len].to_vec())
    }

    fn append(&self, dst: &mut Vec<f32>, src: &Vec<f32>) -> Result<(), Error> {
        dst.extend_from_slice(src);
        Ok(())
    }

    fn add(&self, dst: &mut Vec<f32>, src: &Vec<f32>) -> Result<(), Error> {
        reference::add(dst, src);
        Ok(())
    }

    fn mul_act(&self, x: &mut Vec<f32>, gate: &Vec<f32>, act: Act) -> Result<(), Error> {
        reference::mul_act(x, gate, act);
        Ok(())
    }

    fn hc_gates(
        &self,
        down: &Vec<f32>,
        rows: usize,
        lowrank: usize,
        hc: usize,
        combine: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), Error> {
        Ok(reference::hc_gates(down, rows, lowrank, hc, combine))
    }

    fn hc_mix(
        &self,
        up: &Vec<f32>,
        normed: &Vec<f32>,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<Vec<f32>, Error> {
        Ok(reference::hc_mix(up, normed, rows, hc, d))
    }

    fn hc_inject(
        &self,
        h: &mut Vec<f32>,
        x: &Vec<f32>,
        inject: &Vec<f32>,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<(), Error> {
        reference::hc_inject(h, x, inject, rows, hc, d);
        Ok(())
    }

    fn gated_add(
        &self,
        acc: &mut Vec<f32>,
        x: &Vec<f32>,
        gate: &Vec<f32>,
        rows: usize,
        d: usize,
    ) -> Result<(), Error> {
        reference::gated_add(acc, x, gate, rows, d);
        Ok(())
    }

    fn conv_silu(
        &self,
        state: &mut Vec<f32>,
        x: &Vec<f32>,
        w: &Vec<f32>,
        s: &ConvShape,
    ) -> Result<Vec<f32>, Error> {
        Ok(reference::conv_silu(state, x, w, s))
    }

    fn gdn_gates(
        &self,
        b: &Vec<f32>,
        a: &Vec<f32>,
        a_log: &Vec<f32>,
        dt_bias: &Vec<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        Ok(reference::gdn_gates(b, a, a_log, dt_bias, rows, heads))
    }

    fn gdn(
        &self,
        state: &mut Vec<f32>,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        decay: &Vec<f32>,
        beta: &Vec<f32>,
        s: &GdnShape,
    ) -> Result<Vec<f32>, Error> {
        let mut out = vec![0f32; v.len()];
        self.kernels.gdn(Gdn {
            state,
            q,
            k,
            v,
            decay,
            beta,
            out: &mut out,
            tokens: s.tokens,
            k_heads: s.k_heads,
            cyclic_heads: s.cyclic_heads,
            v_heads: s.v_heads,
            k_dim: s.k_dim,
            v_dim: s.v_dim,
        })?;
        Ok(out)
    }

    fn attention(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        s: &AttnShape,
    ) -> Result<Vec<f32>, Error> {
        let mut out = vec![0f32; q.len()];
        self.kernels.attention(
            &Attention {
                q,
                k,
                v,
                rows: s.rows,
                heads: s.heads,
                kv_heads: s.kv_heads,
                head_dim: s.head_dim,
                offset: s.offset,
                scale: s.scale,
            },
            &mut out,
        )?;
        Ok(out)
    }

    fn ple_gate(
        &self,
        key: &Vec<f32>,
        query: &Vec<f32>,
        value: &Vec<f32>,
        rows: usize,
        hc: usize,
        d: usize,
    ) -> Result<Vec<f32>, Error> {
        Ok(reference::ple_gate(key, query, value, rows, hc, d))
    }
}
