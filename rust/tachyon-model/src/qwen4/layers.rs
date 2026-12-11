//! Qwen4 decoder pieces, op-for-op with `mlx_lm/models/qwen4_exp/layers.py`.
//!
//! Each mixer has one body shared by the prefill slice (`cache = None`) and the
//! cached decode step (see [`super::cache`]): an empty cache state is exactly
//! the zeros the prefill path starts from. GatedDeltaNet runs the ops-based
//! recurrence (`gated_delta_ops`), and attention uses the dense causal mask
//! below the indexer budget and QSA past it ([`super::qsa`]).

use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tachyon_core::config::LayerType;
use tachyon_core::{DType, Error, QuantSpec};
use tachyon_mlx::{HostRows, MlxArray};

use super::ablation::LayerAblation;
use super::cache::{GdnState, KvCache, LAZY_TOKEN, LayerCache, PleState, keep_last};
use super::config::{NgramConfig, OutputGate, Qwen4Config};
use super::fused::{Fused, gdn_supported, mixer_supported, moe_supported, ngram_supported};
use super::moe::{MoeConfig, RouterPolicy, SortPolicy};
use super::moe_cache::{CachedExperts, PROJ_DOWN, PROJ_GATE, PROJ_UP};
use super::ops::{dtype_of, fma_dot, fma32, repeat_heads, reshape, softplus, to_dtype};
use super::qsa::Indexer;
use super::rows_ablate as ab;
use super::weights::{Loader, QuantEmbedding, QuantLinear, i32_array};

pub type R<T> = Result<T, Error>;

/// `RMSNorm`; `weight` already holds the checkpoint's values, and a
/// `group_size` makes it a per-`group_size` RMSNorm over the last axis.
pub struct RmsNorm {
    pub weight: MlxArray,
    pub eps: f32,
    pub group: Option<usize>,
}

impl RmsNorm {
    pub fn load(l: &Loader, name: &str, eps: f32, group: Option<usize>) -> R<Self> {
        Ok(Self {
            weight: l.array(&format!("{name}.weight"))?,
            eps,
            group,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        let Some(group) = self.group else {
            return x.rms_norm(Some(&self.weight), self.eps);
        };
        let shape = x.shape();
        let last = *shape
            .last()
            .ok_or_else(|| Error::InvalidConfig("rms_norm on a scalar".into()))?;
        if last % group != 0 {
            return Err(Error::InvalidConfig(format!(
                "rms_norm group {group} does not divide {last}"
            )));
        }
        let mut grouped = shape[..shape.len() - 1].to_vec();
        grouped.push(last / group);
        grouped.push(group);
        let normed = x
            .reshape(&super::ops::shape_i64(&grouped))?
            .rms_norm(None, self.eps)?;
        let normed = normed.reshape(&super::ops::shape_i64(&shape))?;
        normed.multiply(&self.weight)
    }
}

/// `RMSNormGated`: gate activation then gate scale.
pub struct RmsNormGated {
    pub weight: MlxArray,
    pub eps: f32,
    pub gate: OutputGate,
}

impl RmsNormGated {
    pub fn load(l: &Loader, name: &str, eps: f32, gate: OutputGate) -> R<Self> {
        Ok(Self {
            weight: l.array(&format!("{name}.weight"))?,
            eps,
            gate,
        })
    }

    pub fn forward(&self, x: &MlxArray, gate: &MlxArray) -> R<MlxArray> {
        let out = x.rms_norm(Some(&self.weight), self.eps)?;
        let gate = gate.astype(DType::F32)?;
        let act = match self.gate {
            OutputGate::Sigmoid => gate.sigmoid()?,
            OutputGate::Silu => gate.silu()?,
        };
        out.multiply(&act)?.astype(dtype_of(x)?)
    }
}

/// GatedDeltaNet (linear-attention layer).
pub struct GatedDeltaNet {
    pub n_k: usize,
    pub n_v: usize,
    pub dk: usize,
    pub dv: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_dim: usize,
    pub conv_kernel: usize,
    pub conv: MlxArray,
    pub in_proj_qkv: QuantLinear,
    pub in_proj_z: QuantLinear,
    pub in_proj_b: QuantLinear,
    pub in_proj_a: QuantLinear,
    pub dt_bias: MlxArray,
    pub a_log: MlxArray,
    /// `exp(A_log)` in f32, built once at load.
    pub exp_a: MlxArray,
    pub norm: RmsNormGated,
    pub out_proj: QuantLinear,
    /// Set at load when the fused kernels reproduce this layer.
    pub(crate) fused: bool,
    /// The GPU+ANE column split of the prefill projections (`TACHYON_ANE_PREFILL`), `None` unless attached.
    pub(crate) ane: Option<Box<super::ane::LayerAne>>,
}

impl GatedDeltaNet {
    /// `in_proj_qkv(x)` and `in_proj_z(x)`; the ANE column split for a chunk of a compiled size.
    fn qkv_z(&self, x: &MlxArray) -> R<(MlxArray, MlxArray)> {
        // The rows-ablation probe measures the GPU projections: any probe bit
        // turns the ANE split off.
        if let Some(ane) = self.ane.as_ref().filter(|_| !ab::on(u32::MAX)) {
            if let Some(pair) = ane.qkv_z(x)? {
                return Ok(pair);
            }
        }
        Ok((
            ab::proj(&self.in_proj_qkv, x, ab::DENSE_QKV)?,
            ab::proj(&self.in_proj_z, x, ab::DENSE_Z)?,
        ))
    }

    fn out_proj_forward(&self, flat: &MlxArray) -> R<MlxArray> {
        if let Some(ane) = self.ane.as_ref().filter(|_| !ab::on(u32::MAX)) {
            if let Some(y) = ane.single(true, flat)? {
                return Ok(y);
            }
        }
        ab::proj(&self.out_proj, flat, ab::DENSE_OUT)
    }

    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config) -> R<Self> {
        let spec = &cfg.quant;
        let key_dim = cfg.linear.num_key_heads * cfg.linear.key_head_dim;
        let value_dim = cfg.linear.num_value_heads * cfg.linear.value_head_dim;
        let mut layer = Self {
            n_k: cfg.linear.num_key_heads,
            n_v: cfg.linear.num_value_heads,
            dk: cfg.linear.key_head_dim,
            dv: cfg.linear.value_head_dim,
            key_dim,
            value_dim,
            conv_dim: key_dim * 2 + value_dim,
            conv_kernel: cfg.linear.conv_kernel_dim,
            conv: l.array(&format!("{name}.conv1d.weight"))?,
            in_proj_qkv: l.linear(&format!("{name}.in_proj_qkv"), spec)?,
            in_proj_z: l.linear(&format!("{name}.in_proj_z"), spec)?,
            in_proj_b: l.linear(&format!("{name}.in_proj_b"), spec)?,
            in_proj_a: l.linear(&format!("{name}.in_proj_a"), spec)?,
            dt_bias: l.array(&format!("{name}.dt_bias"))?,
            a_log: l.array(&format!("{name}.A_log"))?,
            exp_a: l
                .array(&format!("{name}.A_log"))?
                .astype(DType::F32)?
                .exp()?,
            norm: RmsNormGated::load(l, &format!("{name}.norm"), cfg.eps, cfg.output_gate)?,
            out_proj: l.linear(&format!("{name}.out_proj"), spec)?,
            fused: false,
            ane: None,
        };
        layer.fused = gdn_supported(&layer);
        Ok(layer)
    }

    /// One cached position through the fused kernels; bit-identical to
    /// [`Self::forward_cached`] with `b == s == 1`.
    pub(crate) fn forward_fused(
        &self,
        fused: &Fused,
        x: &MlxArray,
        st: &mut GdnState,
    ) -> R<MlxArray> {
        self.forward_fused_with(fused, x, st, super::fused::gdn_decode_enabled())
    }

    /// [`Self::forward_fused`] with the conv, recurrence and out-norm as one
    /// dispatch ([`Fused::gdn_decode`]) when `one_dispatch` and the layer
    /// allows it, else as three; the bits are the same.
    pub(crate) fn forward_fused_with(
        &self,
        fused: &Fused,
        x: &MlxArray,
        st: &mut GdnState,
        one_dispatch: bool,
    ) -> R<MlxArray> {
        let conv_state = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[1, self.conv_kernel - 1, self.conv_dim], dtype_of(x)?)?,
        };
        let state = match st.recurrent.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[1, self.n_v, self.dv, self.dk], DType::F32)?,
        };
        let proj = fused.gdn_proj(self, x)?;
        if one_dispatch && super::fused::gdn_decode_supported(self) && state.dtype() == "float32" {
            let step = fused.gdn_decode(self, &proj, &conv_state, &state)?;
            st.conv = Some(step.conv);
            st.recurrent = Some(step.state);
            return self.out_proj.forward(&step.out);
        }
        let pre = fused.gdn_pre(self, &proj, &conv_state)?;
        st.conv = Some(pre.conv);
        let (out, state) = super::gdn::with_shared(|kernel| {
            kernel.forward(
                &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state, 1, 1, self.n_k, self.n_v,
                self.dk, self.dv,
            )
        })?;
        st.recurrent = Some(state);
        let flat = fused.gdn_out(self, &out, &proj.z)?;
        self.out_proj.forward(&flat)
    }

    pub fn forward(&self, x: &MlxArray, b: usize, s: usize) -> R<MlxArray> {
        self.forward_cached(x, b, s, &mut GdnState::default())
    }

    /// [`Self::forward_cached`] for `b == 1` with the elementwise work fused
    /// around MLX's own projections; bit-identical to it. Falls back to it
    /// when the recurrence kernel does not apply.
    pub(crate) fn forward_rows(
        &self,
        fused: &Fused,
        x: &MlxArray,
        b: usize,
        s: usize,
        st: &mut GdnState,
    ) -> R<MlxArray> {
        let recurrent_f32 = st
            .recurrent
            .as_ref()
            .is_none_or(|state| state.dtype() == "float32");
        if !(self.fused && recurrent_f32 && self.n_k == 16 && self.n_v == 32) {
            return self.forward_cached(x, b, s, st);
        }
        let (qkv, z) = self.qkv_z(x)?;
        let b_proj = self.in_proj_b.forward(x)?;
        let a_proj = self.in_proj_a.forward(x)?;
        let conv_state = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[b, self.conv_kernel - 1, self.conv_dim], dtype_of(x)?)?,
        };
        let state = match st.recurrent.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[b, self.n_v, self.dv, self.dk], DType::F32)?,
        };
        let pre = if ab::on(ab::GDN_PRE) {
            // Probe stand-in: constants of the kernel's output shapes.
            let bf = DType::BF16;
            let keep = [&qkv, &b_proj, &a_proj];
            super::fused::GdnPre {
                q: ab::keep(&ab::konst(&[b, s, self.n_k, self.dk], bf, None)?, &keep)?,
                k: ab::keep(&ab::konst(&[b, s, self.n_k, self.dk], bf, Some(0.01))?, &[])?,
                v: ab::keep(&ab::konst(&[b, s, self.n_v, self.dv], bf, None)?, &[])?,
                conv: conv_state.try_clone()?,
                beta: ab::konst(&[b, s, self.n_v], bf, Some(0.5))?,
                g: ab::konst(&[b, s, self.n_v], DType::F32, Some(0.9))?,
            }
        } else {
            fused.gdn_pre_rows(self, &qkv, &b_proj, &a_proj, &conv_state, b, s)?
        };
        st.conv = Some(pre.conv);
        let (out, state) = if ab::on(ab::GDN_REC) {
            // Probe stand-in: `v` is the output shape; the old state passes through.
            (
                ab::keep(&pre.v, &[&pre.q, &pre.k, &pre.g, &pre.beta])?,
                state,
            )
        } else {
            super::gdn::with_shared(|kernel| {
                kernel.forward(
                    &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state, b, s, self.n_k, self.n_v,
                    self.dk, self.dv,
                )
            })?
        };
        st.recurrent = Some(state);
        let flat = if ab::on(ab::GDN_OUT) {
            // Probe stand-in: the recurrence output, reshaped; `z` kept alive.
            ab::keep(&reshape(&out, &[1, b * s, self.value_dim])?, &[&z])?
        } else {
            fused.gdn_out(self, &out, &z)?
        };
        self.out_proj_forward(&flat)
    }

    /// The prefill slice and the cached decode step share one body: an empty
    /// [`GdnState`] is the reference's `cache = None` (zeros conv and state),
    /// a populated one is `cache[0]`/`cache[1]`.
    pub fn forward_cached(
        &self,
        x: &MlxArray,
        b: usize,
        s: usize,
        st: &mut GdnState,
    ) -> R<MlxArray> {
        let dtype = dtype_of(x)?;
        let (mixed, z) = self.qkv_z(x)?;
        let z = reshape(&z, &[b, s, self.n_v, self.dv])?;
        let b_proj = self.in_proj_b.forward(x)?;
        let a_proj = self.in_proj_a.forward(x)?;

        let conv_state = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[b, self.conv_kernel - 1, self.conv_dim], dtype)?,
        };
        let conv_input = tachyon_mlx::concatenate(&[&conv_state, &mixed], 1)?;
        st.conv = Some(keep_last(&conv_input, self.conv_kernel - 1)?);
        let conv_out = conv_input
            .conv1d(&self.conv, 1, 0, 1, self.conv_dim as i32)?
            .silu()?;

        let parts = conv_out.split_at(&[self.key_dim, 2 * self.key_dim], 2)?;
        let q = reshape(&parts[0], &[b, s, self.n_k, self.dk])?;
        let k = reshape(&parts[1], &[b, s, self.n_k, self.dk])?;
        let v = reshape(&parts[2], &[b, s, self.n_v, self.dv])?;

        // normalize_qk: l2-normalize q/k, folding the Dk**-0.5 readout into q.
        let inv = (self.dk as f64).powf(-0.5);
        let rms_eps = (1e-6_f64 * inv * inv) as f32;
        let q = q
            .rms_norm(None, rms_eps)?
            .multiply_scalar((inv * inv) as f32)?;
        let k = k.rms_norm(None, rms_eps)?.multiply_scalar(inv as f32)?;

        let beta = b_proj.sigmoid()?;
        let g = compute_g(&self.exp_a, &a_proj, &self.dt_bias)?;
        let state = match st.recurrent.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[b, self.n_v, self.dv, self.dk], DType::F32)?,
        };
        // The fused kernel's grid is `[32, Dv, B * Hv]` and its state is
        // `[B, Hv, Dv, Dk]`; it was gated to `b == 1` only because the old
        // benchmark never exercised the batch axis. The kernel already indexes
        // `b_idx`.
        let eligible = b >= 1
            && self.dk == 128
            && self.dv == 128
            && self.n_k == 16
            && self.n_v == 32
            && g.shape().len() == 3
            && state.dtype() == "float32";
        let use_wy = super::wy_probe::wy_enabled() && eligible;
        let state_in = if super::wy_probe::armed() {
            Some(state.try_clone()?)
        } else {
            None
        };
        if super::rows::recording() {
            super::rows::put_gdn(super::rows::GdnTape {
                conv_input: conv_input.try_clone()?,
                taps: self.conv_kernel,
                q: q.try_clone()?,
                k: k.try_clone()?,
                v: v.try_clone()?,
                g: g.try_clone()?,
                beta: beta.try_clone()?,
                state: state.try_clone()?,
                n_k: self.n_k,
                n_v: self.n_v,
                dk: self.dk,
                dv: self.dv,
                kernel: eligible && !use_wy,
                wy: use_wy,
            });
        }
        let (out, state) = if use_wy {
            super::wy_probe::wy_gdn(
                &q,
                &k,
                &v,
                &a_proj,
                &self.dt_bias,
                &self.exp_a,
                &beta,
                &state,
                b,
                s,
                self.n_k,
                self.n_v,
                self.dk,
                self.dv,
                wy_chunk(),
            )?
        } else if eligible {
            super::gdn::with_shared(|kernel| {
                kernel.forward(
                    &q, &k, &v, &g, &beta, &state, b, s, self.n_k, self.n_v, self.dk, self.dv,
                )
            })?
        } else {
            gated_delta_ops(
                &q, &k, &v, &g, &beta, b, s, self.n_v, self.dk, self.dv, state,
            )?
        };
        if let Some(state_in) = state_in {
            super::wy_probe::record(
                b,
                s,
                self.n_k,
                self.n_v,
                self.dk,
                self.dv,
                &q,
                &k,
                &v,
                &g,
                &beta,
                &a_proj,
                &self.dt_bias,
                &self.exp_a,
                &state_in,
                &state,
                &out,
            )?;
        }
        crate::probe::tap("gdn_state", &state);
        st.recurrent = Some(state);

        let gated = self.norm.forward(&out, &z)?;
        let flat = reshape(&gated, &[b, s, self.value_dim])?;
        self.out_proj_forward(&flat)
    }
}

/// Chunk size for the `TACHYON_WY` substitute (default 32).
fn wy_chunk() -> usize {
    static C: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("TACHYON_WY_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32)
    });
    *C
}

/// `compute_g` = `exp(-exp(A_log) * softplus(a + dt_bias))`.
pub(crate) fn compute_g(exp_a: &MlxArray, a: &MlxArray, dt_bias: &MlxArray) -> R<MlxArray> {
    let x = a.add(dt_bias)?;
    let sp = softplus(&x)?;
    let scaled = sp.astype(DType::F32)?.multiply(exp_a)?;
    scaled.multiply_scalar(-1.0)?.exp()
}

/// The prefill recurrence: one step per token, f32 state `[B, Hv, Dv, Dk]`,
/// bf16 in/out like the reference.
///
/// The reference's eval path does **not** run `gated_delta_ops`: with
/// `use_kernel = not training` it runs the fused Metal `gated_delta_kernel`,
/// which contracts its three dot/state updates into f32 fma. Those are
/// different f32 values from `a*b` then `+ c` (1 ulp per step), and over 40
/// layers that 1 ulp is amplified into the measured 1.75-2.06 logit drift by
/// the discrete top-k expert routing. The steps below replay the kernel's
/// fma and reduction order (`ops::fma32`, `ops::fma_dot`), which is what makes
/// the captured logits match bit for bit; the reference's own ops path is
/// 1 ulp away from its kernel path from layer 5 on.
pub(crate) fn gated_delta_ops(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    b: usize,
    s: usize,
    n_v: usize,
    dk: usize,
    dv: usize,
    mut state: MlxArray,
) -> R<(MlxArray, MlxArray)> {
    let q = repeat_heads(q, b, s, q.shape()[2], dk, n_v / q.shape()[2].max(1))?;
    let k = repeat_heads(k, b, s, k.shape()[2], dk, n_v / k.shape()[2].max(1))?;
    let dtype = dtype_of(&q)?;
    let qf = q.astype(DType::F32)?;
    let kf = k.astype(DType::F32)?;
    let mut ys: Vec<MlxArray> = Vec::with_capacity(s);
    for t in 0..s {
        let qt = reshape(&step_slice(&qf, t, b, n_v, dk)?, &[b, n_v, 1, dk])?;
        let kt = reshape(&step_slice(&kf, t, b, n_v, dk)?, &[b, n_v, 1, dk])?;
        let vt = step_slice(&v, t, b, n_v, dv)?;
        let gt = g.slice(
            &[0, t as i32, 0],
            &[b as i32, t as i32 + 1, n_v as i32],
            &[1, 1, 1],
        )?;
        let gt = reshape(&gt, &[b, n_v])?;
        let bt = beta.slice(
            &[0, t as i32, 0],
            &[b as i32, t as i32 + 1, n_v as i32],
            &[1, 1, 1],
        )?;
        let bt = reshape(&bt, &[b, n_v])?;

        let decay = reshape(&gt, &[b, n_v, 1, 1])?;
        state = state.multiply(&decay)?;
        // The reference kernel contracts `acc += state*k`, `state += k*delta`
        // and `out += state*q` into f32 fma; see `ops::fma32`/`ops::fma_dot`.
        let kv_mem = fma_dot(&state, &kt)?;
        let delta = vt
            .subtract(&kv_mem)?
            .multiply(&reshape(&bt, &[b, n_v, 1])?)?;
        state = fma32(&kt, &reshape(&delta, &[b, n_v, dv, 1])?, &state)?;
        let y = fma_dot(&state, &qt)?.astype(dtype)?;
        ys.push(reshape(&y, &[b, 1, n_v, dv])?);
    }
    let refs: Vec<&MlxArray> = ys.iter().collect();
    let y = tachyon_mlx::concatenate(&refs, 1)?;
    Ok((y, state))
}

fn step_slice(x: &MlxArray, t: usize, b: usize, heads: usize, d: usize) -> R<MlxArray> {
    let part = x.slice(
        &[0, t as i32, 0, 0],
        &[b as i32, t as i32 + 1, heads as i32, d as i32],
        &[1, 1, 1, 1],
    )?;
    reshape(&part, &[b, heads, d])
}

/// Full attention: dense causal while the keys fit in the indexer budget (the
/// reference's `selection == None` path), QSA past it when `indexer` is set.
pub struct Attention {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: QuantLinear,
    pub o_proj: QuantLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rope_dim: usize,
    pub rope_theta: f32,
    /// The QSA indexer; `None` without its weights or with `TACHYON_QSA=0`.
    pub indexer: Option<Indexer>,
    /// The GPU+ANE column split of the prefill projections (`TACHYON_ANE_PREFILL`), `None` unless attached.
    pub(crate) ane: Option<Box<super::ane::LayerAne>>,
}

impl Attention {
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config) -> R<Self> {
        let spec = &cfg.quant;
        let indexer = if super::qsa::enabled() {
            Indexer::load(l, &format!("{name}.indexer"), cfg)?
        } else {
            None
        };
        Ok(Self {
            indexer,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f64).powf(-0.5) as f32,
            q_proj: l.linear(&format!("{name}.q_proj"), spec)?,
            k_proj: l.linear(&format!("{name}.k_proj"), spec)?,
            v_proj: l.linear(&format!("{name}.v_proj"), spec)?,
            o_proj: l.linear(&format!("{name}.o_proj"), spec)?,
            q_norm: RmsNorm::load(l, &format!("{name}.q_norm"), cfg.eps, None)?,
            k_norm: RmsNorm::load(l, &format!("{name}.k_norm"), cfg.eps, None)?,
            rope_dim: cfg.rope_dim,
            rope_theta: cfg.rope_theta,
            ane: None,
        })
    }

    pub fn forward(&self, x: &MlxArray, b: usize, s: usize) -> R<MlxArray> {
        self.forward_cached(x, b, s, &mut KvCache::default(), 0)
    }

    /// `offset` is the reference's `kv_cache.offset` before the append: the
    /// RoPE position of the first new token and the causal-mask offset.
    pub fn forward_cached(
        &self,
        x: &MlxArray,
        b: usize,
        s: usize,
        kv: &mut KvCache,
        offset: usize,
    ) -> R<MlxArray> {
        let ane = self.ane.as_ref().filter(|_| !ab::on(u32::MAX));
        let qg = match ane.map(|a| a.single(false, x)).transpose()?.flatten() {
            Some(y) => y,
            None => ab::proj(&self.q_proj, x, ab::DENSE_ATTN)?,
        };
        if ab::on(ab::ATTN_CORE) && s > 1 {
            // Probe stand-in: a constant for the gated attention output.
            let gated = ab::konst(&[b, s, self.n_heads * self.head_dim], DType::BF16, None)?;
            return ab::proj(&self.o_proj, &ab::keep(&gated, &[&qg])?, ab::DENSE_ATTN);
        }
        let qg = reshape(&qg, &[b, s, self.n_heads, self.head_dim * 2])?;
        let parts = qg.split(2, 3)?;
        let gate = reshape(&parts[1], &[b, s, self.n_heads * self.head_dim])?;
        let q = self.q_norm.forward(&parts[0])?.transpose(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&reshape(
                &self.k_proj.forward(x)?,
                &[b, s, self.n_kv_heads, self.head_dim],
            )?)?
            .transpose(&[0, 2, 1, 3])?;
        let v = reshape(
            &self.v_proj.forward(x)?,
            &[b, s, self.n_kv_heads, self.head_dim],
        )?
        .transpose(&[0, 2, 1, 3])?;

        let q = q.rope(
            self.rope_dim as i32,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;
        let k = k.rope(
            self.rope_dim as i32,
            false,
            Some(self.rope_theta),
            1.0,
            offset as i32,
        )?;

        // `kv_cache.update_and_fetch(k, v)`: append along the token axis and
        // attend over the whole cache. `keys`/`values` are views into the
        // cache's preallocated buffers, dropped before the next append.
        let (keys, values) = kv.append(&k, &v)?;

        if super::rows::recording()
            && self.indexer.is_some()
        {
            super::rows::put_attn(super::rows::AttnTape {
                before: kv.indexer.try_clone()?,
                x: x.try_clone()?,
            });
        }
        let selection = match &self.indexer {
            Some(indexer) => {
                let sel = indexer.select(x, b, s, &mut kv.indexer, offset)?;
                if super::qsa::probe(super::qsa::PROBE_DENSE) { None } else { sel }
            }
            None => None,
        };
        let out = match &selection {
            Some(sel) => super::qsa::attend(&q, &keys, &values, sel, self.scale)?,
            None => {
                // Nothing reads the indexer cache: keep its graph from growing
                // by evaluating it with this step's attention.
                let deps = kv.indexer.arrays();
                let with_deps;
                let keys = if self.indexer.is_some() && !deps.is_empty() {
                    with_deps = tachyon_mlx::depends(&[&keys], &deps)?.remove(0);
                    &with_deps
                } else {
                    &keys
                };
                if s == 1 {
                    // `create_attention_mask` returns `None` for one row.
                    q.scaled_dot_product_attention(keys, &values, self.scale, None, "")?
                } else if b == 1 && super::rows::exact_rows() {
                    // Verification: each row is the decode step's one-row query
                    // over its own key prefix, not a causal-mask kernel.
                    let mut outs = Vec::with_capacity(s);
                    for i in 0..s {
                        let qi = q
                            .slice(
                                &[0, 0, i as i32, 0],
                                &[1, self.n_heads as i32, i as i32 + 1, self.head_dim as i32],
                                &[1, 1, 1, 1],
                            )?
                            .contiguous()?;
                        let len = (offset + i + 1) as i32;
                        let prefix = |a: &MlxArray| {
                            a.slice(
                                &[0, 0, 0, 0],
                                &[1, self.n_kv_heads as i32, len, self.head_dim as i32],
                                &[1, 1, 1, 1],
                            )?
                            .contiguous()
                        };
                        outs.push(qi.scaled_dot_product_attention(
                            &prefix(keys)?,
                            &prefix(&values)?,
                            self.scale,
                            None,
                            "",
                        )?);
                    }
                    let refs: Vec<&MlxArray> = outs.iter().collect();
                    tachyon_mlx::concatenate(&refs, 2)?
                } else if offset == 0 {
                    q.scaled_dot_product_attention(keys, &values, self.scale, None, "causal")?
                } else {
                    let mask = causal_mask(offset, s)?;
                    q.scaled_dot_product_attention(keys, &values, self.scale, Some(&mask), "")?
                }
            }
        };
        drop((keys, values));

        let out = reshape(
            &out.transpose(&[0, 2, 1, 3])?,
            &[b, s, self.n_heads * self.head_dim],
        )?;
        let gated = out.multiply(&gate.sigmoid()?)?;
        // The rows-ablation probe measures the GPU projections: any probe bit
        // turns the ANE split off.
        if let Some(ane) = self.ane.as_ref().filter(|_| !ab::on(u32::MAX)) {
            if let Some(y) = ane.single(true, &gated)? {
                return Ok(y);
            }
        }
        ab::proj(&self.o_proj, &gated, ab::DENSE_ATTN)
    }
}

/// `create_causal_mask(N, offset)` as a `[1, 1, N, offset + N]` bool mask.
fn causal_mask(offset: usize, s: usize) -> R<MlxArray> {
    let total = offset + s;
    let left =
        MlxArray::arange(offset as f64, total as f64, 1.0, DType::I32)?.reshape(&[s as i64, 1])?;
    let right =
        MlxArray::arange(0.0, total as f64, 1.0, DType::I32)?.reshape(&[1, total as i64])?;
    let mask = left.greater_equal(&right)?;
    mask.reshape(&[1, 1, s as i64, total as i64])
}

/// Dense SwiGLU MLP (shared expert).
pub struct Mlp {
    pub gate: QuantLinear,
    pub up: QuantLinear,
    pub down: QuantLinear,
}

impl Mlp {
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config) -> R<Self> {
        let spec = &cfg.quant;
        Ok(Self {
            gate: l.linear(&format!("{name}.gate_proj"), spec)?,
            up: l.linear(&format!("{name}.up_proj"), spec)?,
            down: l.linear(&format!("{name}.down_proj"), spec)?,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        let gate = self.gate.forward(x)?.silu()?;
        let up = self.up.forward(x)?;
        self.down.forward(&gate.multiply(&up)?)
    }
}

/// One expert-batched projection (`SwitchLinear`), the quantized gather path.
pub struct SwitchLinear {
    pub w: QuantLinear,
    pub hidden: usize,
}

impl SwitchLinear {
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config) -> R<Self> {
        Ok(Self {
            w: l.linear(name, &cfg.quant)?,
            hidden: cfg.moe_hidden,
        })
    }

    /// `mx.gather_qmm(x, w, scales, biases, rhs_indices=idx, transpose=True)`,
    /// with `x` shaped `[B, S, 1, 1, D]` like the reference's `expand_dims(-2, -3)`.
    pub fn forward(&self, x: &MlxArray, idx: &MlxArray, sorted_indices: bool) -> R<MlxArray> {
        if sorted_indices {
            if let Some(rows) = super::moe_qmm::prepare(idx, self.experts())? {
                return self.forward_sorted(x, idx, &rows);
            }
        }
        self.forward_mlx(x, idx, sorted_indices)
    }

    /// The sorted gather by `idx`, whose expert offsets are `rows`: MLX's
    /// `gather_qmm_rhs` bits through the short-tile kernel where it applies.
    pub(crate) fn forward_sorted(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        rows: &super::moe_qmm::SortedGather,
    ) -> R<MlxArray> {
        if let Some(y) = super::moe_qmm::forward(&(&self.w).into(), x, rows)? {
            return Ok(y);
        }
        self.forward_mlx(x, idx, true)
    }

    pub(crate) fn experts(&self) -> usize {
        self.w.weight.shape().first().copied().unwrap_or(0)
    }

    pub(crate) fn forward_mlx(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        sorted_indices: bool,
    ) -> R<MlxArray> {
        tachyon_mlx::gather_qmm(
            x,
            &self.w.weight,
            &self.w.scales,
            self.w.biases.as_ref(),
            Some(idx),
            true,
            self.w.group_size,
            self.w.bits,
            &self.w.mode,
            sorted_indices,
        )
    }
}

/// `SwitchGLU`: gate/up/down over the routed experts.
pub struct SwitchGlu {
    pub gate: SwitchLinear,
    pub up: SwitchLinear,
    pub down: SwitchLinear,
    /// Lazily concatenated gate/up weights for [`super::moe::GateUpFusion::Fused`].
    pub(crate) fused: OnceCell<super::moe::FusedGateUp>,
    /// `TACHYON_MOE_CACHE=1`: `gate`/`up`/`down` are zero-expert placeholders
    /// and every routed gather goes through this hot-set cache.
    pub(crate) cache: Option<CachedExperts>,
}

impl SwitchGlu {
    pub fn new(gate: SwitchLinear, up: SwitchLinear, down: SwitchLinear) -> Self {
        Self {
            gate,
            up,
            down,
            fused: OnceCell::new(),
            cache: None,
        }
    }

    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config, layer: usize) -> R<Self> {
        if let Some(cache) = l.moe_cache() {
            let cache = cache.clone();
            let placeholder = |proj| cache.borrow().placeholder(layer, proj);
            return Ok(Self {
                gate: SwitchLinear {
                    w: placeholder(PROJ_GATE)?,
                    hidden: cfg.moe_hidden,
                },
                up: SwitchLinear {
                    w: placeholder(PROJ_UP)?,
                    hidden: cfg.moe_hidden,
                },
                down: SwitchLinear {
                    w: placeholder(PROJ_DOWN)?,
                    hidden: cfg.moe_hidden,
                },
                fused: OnceCell::new(),
                cache: Some(CachedExperts { cache, layer }),
            });
        }
        Ok(Self::new(
            SwitchLinear::load(l, &format!("{name}.gate_proj"), cfg)?,
            SwitchLinear::load(l, &format!("{name}.up_proj"), cfg)?,
            SwitchLinear::load(l, &format!("{name}.down_proj"), cfg)?,
        ))
    }

    /// `[B, S, topk, D]`. The reference sorts the 64+ routed rows by expert;
    /// sorting only reorders rows, each row's dot product is unchanged, so the
    /// unsorted gather is the same arithmetic. The optional sorted policy keeps
    /// that ordering for the batch case; either way the rows are put back
    /// before the weighted sum.
    pub fn forward(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        b: usize,
        s: usize,
        top_k: usize,
        policy: &RouterPolicy,
    ) -> R<MlxArray> {
        let d = x.shape()[x.shape().len() - 1];
        let (down, sorted) = self.forward_rows(x, idx, b, s, top_k, policy)?;
        // x.squeeze(-2)
        let out = reshape(&down, &[b, s, top_k, d])?;
        match &sorted {
            Some(sorted) => {
                let rows = b * s * top_k;
                let flat = reshape(&out, &[rows, d])?;
                Ok(reshape(&flat.take(&sorted.inverse, 0)?, &[b, s, top_k, d])?)
            }
            None => Ok(out),
        }
    }

    /// The down projection of every routed row, `[b, s, top_k, 1, d]`, in
    /// sorted order when the policy sorts (with the permutation to undo it).
    pub(crate) fn forward_rows(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        b: usize,
        s: usize,
        top_k: usize,
        policy: &RouterPolicy,
    ) -> R<(MlxArray, Option<super::moe::SortedRows>)> {
        let d = x.shape()[x.shape().len() - 1];
        let x5 = reshape(x, &[b, s, 1, 1, d])?;
        let sorted = if policy.sort_rows {
            Some(super::moe::sort_routed_rows(idx, b, s, top_k)?)
        } else {
            None
        };
        // Sorting pairs each sorted expert with the activation of the row it
        // came from: routed row `r` belongs to position `r / top_k`, which is
        // the reference's `x.flatten(0, -3)[order // M]`.
        let x_in = match &sorted {
            Some(sorted) if ab::on(ab::MOE_PERMUTE) => {
                // Probe stand-in: a constant of the permuted shape.
                let konst = ab::konst(&[b, s, top_k, 1, d], DType::BF16, None)?;
                ab::keep(&konst, &[x, &sorted.order])?
            }
            Some(sorted) => {
                let source = sorted.order.floor_divide_scalar(top_k as f32)?;
                let rows = reshape(x, &[b * s, 1, d])?.take(&source, 0)?;
                reshape(&rows, &[b, s, top_k, 1, d])?
            }
            None => x5,
        };
        let gather_idx = sorted.as_ref().map_or(idx, |sorted| &sorted.indices);
        if ab::on(ab::MOE_GATHER) {
            // Probe stand-in: skip gate/up/down and silu*up; `x_in` has the
            // shape of the down output.
            return Ok((ab::keep(&x_in, &[gather_idx])?, sorted));
        }
        // The reference passes `sorted_indices=True` whenever it sorts; that
        // selects MLX's MMA gather (`gather_qmm_rhs`) above 4 * experts rows.
        // `TACHYON_SORTED_QMM=0` restores the per-row gather.
        let sorted_qmm =
            sorted.is_some() && std::env::var("TACHYON_SORTED_QMM").map_or(true, |v| v != "0");
        let down = if let Some(cached) = &self.cache {
            // One host read of the router ids per layer; the union of experts
            // that run is stacked and the resident kernels run over it
            // (see `moe_cache::forward_union`). `x` also feeds the router
            // lookahead that prefetches a later layer's experts.
            super::moe_cache::forward_union(cached, Some(x), &x_in, gather_idx, policy, sorted_qmm)?
        } else {
            // Where MLX would run `gather_qmm_rhs`, the expert offsets are
            // found once and the three products run with short row tiles.
            let rows = if sorted_qmm {
                super::moe_qmm::prepare(gather_idx, self.gate.experts())?
            } else {
                None
            };
            let run = |l: &SwitchLinear, x: &MlxArray| match &rows {
                Some(rows) => l.forward_sorted(x, gather_idx, rows),
                None => l.forward_mlx(x, gather_idx, sorted_qmm),
            };
            let act = if ab::on(ab::MOE_GU) {
                // Probe stand-in: a constant of the activation's shape.
                let inner = self.gate.w.weight.shape()[1];
                let konst = ab::konst(&[b, s, top_k, 1, inner], DType::BF16, None)?;
                ab::keep(&konst, &[&x_in, gather_idx])?
            } else {
                let (gate, up) = if policy.fuse_gate_up {
                    self.fused_gate_up()?
                        .gate_up_rows(&x_in, gather_idx, sorted_qmm, rows.as_ref())?
                } else {
                    let up = run(&self.up, &x_in)?;
                    let gate = run(&self.gate, &x_in)?;
                    (gate, up)
                };
                gate.silu()?.multiply(&up)?
            };
            if ab::on(ab::MOE_DOWN) {
                ab::keep(&x_in, &[&act])?
            } else {
                run(&self.down, &act)?
            }
        };
        Ok((down, sorted))
    }
}

/// `SparseMoeBlock`: top-k routed experts plus the gate-scaled shared expert.
pub struct Moe {
    pub top_k: usize,
    /// `mlp.gate.weight`, `[num_experts, hidden]` bf16 (the router is not quantized).
    pub gate: MlxArray,
    /// `gate.T`, `[hidden, num_experts]`, ready for the f32 matmul.
    pub gate_t: MlxArray,
    pub switch: SwitchGlu,
    pub shared: Mlp,
    pub shared_gate: QuantLinear,
    /// Routing flags: the reference rule (sort at 64 routed rows) unless
    /// `TACHYON_SORT_ROWS=0`.
    pub cfg: MoeConfig,
}

impl Moe {
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config, layer: usize) -> R<Self> {
        let gate = l.array(&format!("{name}.gate.weight"))?;
        let gate_t = gate.transpose(&[1, 0])?;
        Ok(Self {
            top_k: cfg.top_k,
            gate,
            gate_t,
            switch: SwitchGlu::load(l, &format!("{name}.switch_mlp"), cfg, layer)?,
            shared: Mlp::load(l, &format!("{name}.shared_expert"), cfg)?,
            shared_gate: l.linear(&format!("{name}.shared_expert_gate"), &cfg.quant)?,
            cfg: {
                // mlx_lm sorts routed rows by expert at `indices.size >= 64`;
                // matching it is both the long-prompt reference and 4.8x
                // faster MoE prefill at 1024 rows. `TACHYON_SORT_ROWS=0`
                // keeps the unsorted path.
                let mut cfg = MoeConfig::default();
                if std::env::var("TACHYON_SORT_ROWS").map_or(true, |v| v != "0") {
                    cfg.sort_policy = SortPolicy::WhenBatchAtLeast64;
                }
                cfg
            },
        })
    }

    pub fn forward(&self, x: &MlxArray, b: usize, s: usize) -> R<MlxArray> {
        let n_experts = self.gate.shape()[0];
        if self.top_k == 0 || self.top_k > n_experts {
            return Err(Error::InvalidConfig(format!(
                "top_k {} must be in 1..={n_experts}",
                self.top_k
            )));
        }
        let policy = self.cfg.policy(b * s * self.top_k);
        let router = to_dtype(x, policy.router_dtype)?;
        let logits = if b == 1 && s > 1 && super::rows::exact_rows() {
            // Verification: the decode step's one-row router product per row.
            let width = router.shape()[2] as i32;
            let mut parts = Vec::with_capacity(s);
            for i in 0..s as i32 {
                let row = router.slice(&[0, i, 0], &[1, i + 1, width], &[1, 1, 1])?;
                parts.push(row.contiguous()?.matmul(&self.gate_t)?);
            }
            let refs: Vec<&MlxArray> = parts.iter().collect();
            tachyon_mlx::concatenate(&refs, 1)?
        } else {
            router.matmul(&self.gate_t)?
        };
        crate::probe::tap_router(&logits, self.top_k);
        if b * s > 1
            && b * s * self.top_k < 4 * n_experts
            && super::fused::enabled()
            && x.dtype() == "bfloat16"
            && super::fused::moe_supported(self)
        {
            let d = x.shape()[x.shape().len() - 1];
            let (shared, share) = self.shared_parts(x)?;
            let out = super::fused::with_shared(|fused| {
                fused.moe_rows(self, x, &logits, &share, &shared)
            })?;
            return reshape(&out, &[b, s, d]);
        }
        let rank = logits.shape().len();
        let axis = (rank - 1) as i32;
        let neg = logits.multiply_scalar(-1.0)?;
        let idx = neg.argpartition(self.top_k as i32 - 1, axis)?;
        let idx = idx.slice(
            &[0, 0, 0],
            &[b as i32, s as i32, self.top_k as i32],
            &[1, 1, 1],
        )?;
        let scores = logits.take_along_axis(&idx, axis)?;
        let w = to_dtype(&scores, policy.score_dtype)?.softmax(axis)?;
        if policy.sort_rows && policy.score_dtype == DType::F32 && super::fused::enabled() {
            let (down, sorted) = self
                .switch
                .forward_rows(x, &idx, b, s, self.top_k, &policy)?;
            let d = x.shape()[x.shape().len() - 1];
            let (shared, share) = self.shared_parts(x)?;
            let experts = match sorted {
                Some(sorted) => {
                    let bf16 = [&down, &shared, &share, x]
                        .iter()
                        .all(|a| a.dtype() == "bfloat16");
                    if ab::on(ab::MOE_WSUM) {
                        // Probe stand-in: the shared expert output; the routed
                        // side is kept in the graph.
                        let out = ab::keep(&shared, &[&down, &sorted.inverse, &w, &share])?;
                        return reshape(&out, &[b, s, d]);
                    }
                    if bf16 && matches!(sorted.inverse.dtype().as_str(), "uint32" | "int32") {
                        let out = super::fused::with_shared(|fused| {
                            fused.moe_wsum(
                                &down,
                                &sorted.inverse,
                                &w,
                                &share,
                                &shared,
                                b * s,
                                d,
                                self.top_k,
                            )
                        })?;
                        return reshape(&out, &[b, s, d]);
                    }
                    let flat = reshape(&down, &[b * s * self.top_k, d])?;
                    reshape(&flat.take(&sorted.inverse, 0)?, &[b, s, self.top_k, d])?
                }
                None => reshape(&down, &[b, s, self.top_k, d])?,
            };
            let w = reshape(&w, &[b, s, self.top_k, 1])?;
            let routed = experts.multiply(&w)?.sum(&[(rank - 1) as i32], false)?;
            let routed = routed.astype(dtype_of(x)?)?;
            return routed.add(&share.multiply(&shared)?);
        }
        let experts = self.switch.forward(x, &idx, b, s, self.top_k, &policy)?;
        let w = reshape(&w, &[b, s, self.top_k, 1])?;
        let routed = experts.multiply(&w)?.sum(&[(rank - 1) as i32], false)?;
        let routed = routed.astype(dtype_of(x)?)?;
        let (shared, shared_gate) = self.shared_parts(x)?;
        routed.add(&shared_gate.multiply(&shared)?)
    }

    /// `(shared expert output, sigmoid gate)`. Probe: with `MOE_SHARED` the
    /// pair is `x` and a slice of `x`; the gate and expert weights stay unread.
    fn shared_parts(&self, x: &MlxArray) -> R<(MlxArray, MlxArray)> {
        if ab::on(ab::MOE_SHARED) {
            let shape = x.shape();
            let last = shape.len() - 1;
            let start = vec![0i32; shape.len()];
            let mut stop: Vec<i32> = shape.iter().map(|&v| v as i32).collect();
            stop[last] = 1;
            let share = x.slice(&start, &stop, &vec![1; shape.len()])?;
            return Ok((x.try_clone()?, share));
        }
        Ok((self.shared.forward(x)?, self.shared_gate.forward(x)?.sigmoid()?))
    }
}

/// `GatedResidual` hyper-connection mixer.
pub struct GatedResidual {
    pub norm: RmsNorm,
    pub down: QuantLinear,
    pub up: QuantLinear,
    pub hc: usize,
    pub d: usize,
    pub lowrank: usize,
    pub combine: bool,
}

impl GatedResidual {
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config, combine: bool) -> R<Self> {
        let spec = &cfg.quant;
        Ok(Self {
            norm: RmsNorm::load(l, &format!("{name}.hc_norm"), cfg.eps, Some(cfg.hidden))?,
            down: l.linear(&format!("{name}.input_mix_weight_down"), spec)?,
            up: l.linear(&format!("{name}.input_mix_weight_up"), spec)?,
            hc: cfg.hc,
            d: cfg.hidden,
            lowrank: cfg.lowrank,
            combine,
        })
    }

    /// `(mixed, Some(inject))` for the layer mixers, `(mixed, None)` for the final one.
    pub fn forward(&self, hyper: &MlxArray, b: usize, s: usize) -> R<(MlxArray, Option<MlxArray>)> {
        let normed = self.norm.forward(hyper)?;
        let down = self.down.forward(&normed)?;
        let parts = down.split_at(&[self.lowrank], 2)?;
        let w = parts[0].divide_scalar(self.hc as f32)?.silu()?;
        let w = self.up.forward(&w)?.sigmoid()?;
        let w = reshape(&w, &[b, s, self.hc, self.d])?;
        let normed = reshape(&normed, &[b, s, self.hc, self.d])?;
        let mixed = w.multiply(&normed)?.mean(&[2], false)?;
        if !self.combine {
            return Ok((mixed, None));
        }
        let inject = parts[1]
            .divide_scalar(self.hc as f32)?
            .sigmoid()?
            .multiply_scalar(2.0)?;
        Ok((mixed, Some(inject)))
    }
}

/// `_inject`: add `x` to every hyper-connection stream, scaled per stream.
pub fn inject_hyper(
    hyper: &MlxArray,
    x: &MlxArray,
    inject: &MlxArray,
    b: usize,
    s: usize,
) -> R<MlxArray> {
    let d = x.shape()[x.shape().len() - 1];
    let hc = inject.shape()[inject.shape().len() - 1];
    let xr = reshape(x, &[b, s, 1, d])?;
    let ir = reshape(inject, &[b, s, hc, 1])?;
    let prod = reshape(&xr.multiply(&ir)?, &[b, s, hc * d])?;
    hyper.add(&prod)
}

/// Where the merged n-gram table lives.
pub enum NGramTable {
    /// Copied into MLX like every other weight.
    Device(QuantEmbedding),
    /// Left in the checkpoint files; each step reads only the rows it needs
    /// (16 of ~160M) through a bounded host row cache (`F_NOCACHE` reads,
    /// `TACHYON_PLE_CACHE_MB`), or with `TACHYON_PLE_CACHE_MB=0` through
    /// mmapped shards, so the 11.5 GB table stays evictable page cache.
    Host {
        rows: HostRows,
        group_size: i32,
        bits: i32,
        mode: String,
    },
}

/// The n-gram hash tables of one PLE site; all heads share one merged table.
pub struct NGramEmbedding {
    pub table: NGramTable,
    pub cfg: NgramConfig,
}

impl NGramEmbedding {
    /// Host rows unless `TACHYON_PLE_HOST=0`.
    pub fn load(l: &Loader, name: &str, cfg: &NgramConfig, spec: &QuantSpec) -> R<Self> {
        let host = std::env::var("TACHYON_PLE_HOST").map_or(true, |v| v != "0");
        let table = if host {
            NGramTable::Host {
                rows: l.host_rows(name)?,
                group_size: spec.group_size as i32,
                bits: spec.bits as i32,
                mode: spec.mode.clone(),
            }
        } else {
            NGramTable::Device(l.embedding(name, spec)?)
        };
        Ok(Self {
            table,
            cfg: cfg.clone(),
        })
    }

    /// Merged-table row of every head for the n-gram hashes of the new tokens.
    ///
    /// `history` is the `n-1` tokens before the new ones; a new sequence starts at
    /// EOS, and older tokens past an EOS read as EOS (`_shift_right_ignore_eos`).
    pub fn indices(&self, ids: &[u32], history: &[u32], b: usize, s: usize) -> R<Vec<i32>> {
        let n = self.cfg.size;
        let prev = n - 1;
        if history.len() != prev {
            return Err(Error::InvalidConfig(format!(
                "n-gram history holds {} tokens, needs {prev}",
                history.len()
            )));
        }
        let eos = self.cfg.eos;
        let mut combined = Vec::with_capacity(prev + s);
        combined.extend_from_slice(history);
        combined.extend_from_slice(ids);
        let mut indices = Vec::with_capacity(b * s * self.cfg.heads);
        for _row in 0..b {
            for t in 0..s {
                let mut hash = 0i64;
                let mut prev_eos = false;
                let pos = prev + t;
                for step in 0..n {
                    // `_shift_right_ignore_eos`: a token older than one already
                    // read as EOS reads as EOS, and a new row starts at EOS.
                    let token = if step > pos || prev_eos {
                        eos
                    } else {
                        combined[pos - step]
                    };
                    prev_eos = token == eos;
                    let value = (token as i64).wrapping_mul(self.cfg.multipliers[step]);
                    hash = if step == 0 { value } else { hash ^ value };
                    if step >= 1 {
                        let lo = (step - 1) * self.cfg.heads_per_ngram;
                        for h in 0..self.cfg.heads_per_ngram {
                            let head = lo + h;
                            let size = self.cfg.vocab_sizes[head] as i64;
                            indices.push(self.cfg.offsets[head] as i32 + (hash % size) as i32);
                        }
                    }
                }
            }
        }
        Ok(indices)
    }

    /// Starts reading the rows of a later `ids` (with the `n-1` tokens before
    /// them as `history`) into the host row cache, on a background thread, so
    /// the `forward_with_history` of that chunk finds them cached. Meant for
    /// prefill: call it for chunk i+1 before running chunk i. No-op for a
    /// device table or with `TACHYON_PLE_CACHE_MB=0`; never changes any output.
    pub fn prefetch(&self, ids: &[u32], history: &[u32]) -> R<()> {
        if let NGramTable::Host { rows, .. } = &self.table {
            let indices = self.indices(ids, history, 1, ids.len())?;
            rows.prefetch(&indices)?;
        }
        Ok(())
    }

    /// Host row cache counters (hits, misses, bytes read, read time), if the
    /// table is on the host.
    pub fn host_stats(&self) -> Option<tachyon_mlx::HostRowsStats> {
        match &self.table {
            NGramTable::Host { rows, .. } => rows.stats().ok(),
            NGramTable::Device(_) => None,
        }
    }

    /// The merged table's rows for the n-gram hashes of the new tokens.
    pub fn forward_with_history(
        &self,
        ids: &[u32],
        history: &[u32],
        b: usize,
        s: usize,
    ) -> R<MlxArray> {
        let indices = self.indices(ids, history, b, s)?;
        if let NGramTable::Host { rows, .. } = &self.table {
            // Host indices: copy the rows on this thread. A CPU-stream gather
            // would leave the GPU spinning in a fence while page faults on the
            // mapping are served, and under swap that hit the GPU watchdog.
            let t0 = PLE_GATHER_COUNTING
                .load(Ordering::Relaxed)
                .then(std::time::Instant::now);
            let cols = rows.gather_host(&indices, &[b, s, self.cfg.heads])?;
            if let Some(t0) = t0 {
                PLE_GATHER_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                PLE_GATHER_ROWS.fetch_add(indices.len() as u64, Ordering::Relaxed);
            }
            return self.host_rows_emb(cols, b, s);
        }
        let idx = i32_array(&[b, s, self.cfg.heads], &indices)?;
        self.rows(&idx, b, s)
    }

    /// The dequantized rows `idx`, `[b, s, heads]`, as `[b, s, heads * head_dim]`.
    pub fn rows(&self, idx: &MlxArray, b: usize, s: usize) -> R<MlxArray> {
        match &self.table {
            NGramTable::Device(table) => {
                let weight = table.weight.take(idx, 0)?;
                let scales = table.scales.take(idx, 0)?;
                let biases = match &table.biases {
                    Some(biases) => Some(biases.take(idx, 0)?),
                    None => None,
                };
                let emb = table.dequantize(&weight, &scales, biases.as_ref())?;
                Ok(reshape(&emb, &[b, s, self.cfg.heads * self.cfg.head_dim])?)
            }
            NGramTable::Host { rows, .. } => self.host_rows_emb(rows.gather(idx)?, b, s),
        }
    }

    /// Dequantized host-table columns (weight, scales, optional biases) as
    /// `[b, s, heads * head_dim]`.
    fn host_rows_emb(&self, cols: Vec<MlxArray>, b: usize, s: usize) -> R<MlxArray> {
        let NGramTable::Host {
            group_size,
            bits,
            mode,
            ..
        } = &self.table
        else {
            return Err(Error::InvalidConfig(
                "n-gram table is not on the host".into(),
            ));
        };
        let mut cols = cols.into_iter();
        let (Some(weight), Some(scales)) = (cols.next(), cols.next()) else {
            return Err(Error::InvalidConfig(
                "n-gram host rows lack weight or scales".into(),
            ));
        };
        let biases = cols.next();
        let emb = weight.dequantize(&scales, biases.as_ref(), *group_size, *bits, mode)?;
        Ok(reshape(&emb, &[b, s, self.cfg.heads * self.cfg.head_dim])?)
    }
}

/// The `prev` tokens of n-gram history a cold prefill of `tokens` holds at
/// position `start`: EOS padding at the prompt start, then the tokens before
/// `start` (what [`PleLayer`]'s `advance` keeps).
fn prompt_history(eos: u32, prev: usize, tokens: &[u32], start: usize) -> Vec<u32> {
    let mut history = vec![eos; prev.saturating_sub(start)];
    history.extend_from_slice(&tokens[start.saturating_sub(prev)..start]);
    history
}

#[cfg(test)]
mod prompt_history_tests {
    use super::prompt_history;

    #[test]
    fn matches_the_history_a_prefill_advances() {
        let (eos, prev) = (7u32, 4usize);
        let tokens: Vec<u32> = (100..140).collect();
        // The cold path: start from EOS padding, extend by each chunk, keep
        // the last `prev` (PleLayer::history / advance), for every chunking.
        for chunk in [1usize, 2, 3, 5, 16] {
            let mut history = vec![eos; prev];
            let mut at = 0;
            while at < tokens.len() {
                assert_eq!(prompt_history(eos, prev, &tokens, at), history, "at {at}");
                let end = (at + chunk).min(tokens.len());
                history.extend_from_slice(&tokens[at..end]);
                history.drain(..history.len() - prev);
                at = end;
            }
        }
    }
}

/// PLE layer: gate the n-gram embedding against the hyper streams, then a
/// dilated short conv.
pub struct PleLayer {
    pub ngram: NGramEmbedding,
    pub key_proj: QuantLinear,
    pub value_proj: QuantLinear,
    pub norm_key: RmsNorm,
    pub norm_query: RmsNorm,
    pub norm_conv: RmsNorm,
    pub conv: MlxArray,
    pub dilation: usize,
    pub state_len: usize,
    pub hc: usize,
    pub d: usize,
}

impl PleLayer {
    pub fn load(
        l: &Loader,
        name: &str,
        cfg: &Qwen4Config,
        ple: &super::config::PleConfig,
    ) -> R<Self> {
        let spec = &cfg.quant;
        Ok(Self {
            ngram: NGramEmbedding::load(
                l,
                &format!("{name}.ple_embedding.ngram_embedding"),
                &ple.ngram,
                spec,
            )?,
            key_proj: l.linear(&format!("{name}.key_proj"), spec)?,
            value_proj: l.linear(&format!("{name}.value_proj"), spec)?,
            norm_key: RmsNorm::load(l, &format!("{name}.norm_key"), cfg.eps, Some(cfg.hidden))?,
            norm_query: RmsNorm::load(l, &format!("{name}.norm_query"), cfg.eps, Some(cfg.hidden))?,
            norm_conv: RmsNorm::load(l, &format!("{name}.norm_conv"), cfg.eps, Some(cfg.hidden))?,
            conv: l.array(&format!("{name}.conv1d.weight"))?,
            dilation: ple.ngram.size,
            state_len: ple.state_len,
            hc: cfg.hc,
            d: cfg.hidden,
        })
    }

    pub fn forward(&self, hidden: &MlxArray, ids: &[u32], b: usize, s: usize) -> R<MlxArray> {
        self.forward_cached(hidden, ids, b, s, &mut PleState::default())
    }

    /// An empty [`PleState`] is the reference's `cache = None`: zero short-conv
    /// state and an EOS n-gram history.
    ///
    /// `b = 1` uses the shared `st.history`. `b > 1` uses one history per row
    /// (`st.histories`, seeded from `st.history` on the first batched call);
    /// each row's n-gram indices are computed from its own token history, then
    /// the rows are concatenated before the shared gate/conv. This makes
    /// distinct prompts valid in one batch.
    pub fn forward_cached(
        &self,
        hidden: &MlxArray,
        ids: &[u32],
        b: usize,
        s: usize,
        st: &mut PleState,
    ) -> R<MlxArray> {
        if b == 0 || ids.len() != b * s {
            return Err(Error::InvalidConfig(format!(
                "PLE forward takes {b} x {s} ids, got {}",
                ids.len()
            )));
        }
        if b == 1 {
            let history = self.history(st)?;
            if super::rows::recording() {
                let keep = self.ngram.cfg.size - 1;
                let used = history.clone();
                super::rows::with_ple(|t| {
                    t.history = Some(used);
                    t.keep = keep;
                });
            }
            let emb = self.ngram.forward_with_history(ids, &history, b, s)?;
            st.history = self.advance(history, &ids[..s]);
            return self.gate_conv(hidden, &emb, b, s, st);
        }
        if st.histories.len() != b {
            let base = self.history(st)?;
            st.histories = (0..b).map(|_| base.clone()).collect();
        }
        let mut embs = Vec::with_capacity(b);
        for row in 0..b {
            let start = row * s;
            let row_ids = &ids[start..start + s];
            embs.push(
                self.ngram
                    .forward_with_history(row_ids, &st.histories[row], 1, s)?,
            );
        }
        let refs: Vec<&MlxArray> = embs.iter().collect();
        let emb = tachyon_mlx::concatenate(&refs, 0)?;
        for row in 0..b {
            let start = row * s;
            let row_ids = &ids[start..start + s];
            st.histories[row] = self.advance(st.histories[row].clone(), row_ids);
        }
        self.gate_conv(hidden, &emb, b, s, st)
    }

    /// [`Self::forward_cached`] for one position whose token is a one-element
    /// u32 array that may still be on the device; the history keeps
    /// [`LAZY_TOKEN`] for it until `Cache::resolve_lazy`.
    pub(crate) fn forward_device(
        &self,
        fused: &Fused,
        hidden: &MlxArray,
        token: &MlxArray,
        st: &mut PleState,
    ) -> R<MlxArray> {
        let history = self.history(st)?;
        let idx = fused.ngram_index(&self.ngram.cfg, token, &history)?;
        let emb = self.ngram.rows(&idx, 1, 1)?;
        st.history = self.advance(history, &[LAZY_TOKEN]);
        self.gate_conv(hidden, &emb, 1, 1, st)
    }

    /// Starts reading the n-gram rows of prompt positions `start..end` into
    /// the host row cache (see [`NGramEmbedding::prefetch`]). The history is
    /// the one a cold prefill of `tokens` has at `start`: the `n-1` tokens
    /// before it, EOS-padded at the prompt start, as [`Self::advance`] builds
    /// it. A restored snapshot carries the same tokens, so it agrees.
    pub fn prefetch_prompt(&self, tokens: &[u32], start: usize, end: usize) -> R<()> {
        let end = end.min(tokens.len());
        if start >= end {
            return Ok(());
        }
        let history = prompt_history(self.ngram.cfg.eos, self.ngram.cfg.size - 1, tokens, start);
        self.ngram.prefetch(&tokens[start..end], &history)
    }

    fn history(&self, st: &PleState) -> R<Vec<u32>> {
        if st.history.contains(&LAZY_TOKEN) {
            return Err(Error::InvalidConfig(
                "n-gram history holds an unresolved device token".into(),
            ));
        }
        Ok(if st.history.is_empty() {
            vec![self.ngram.cfg.eos; self.ngram.cfg.size - 1]
        } else {
            st.history.clone()
        })
    }

    fn advance(&self, mut history: Vec<u32>, ids: &[u32]) -> Vec<u32> {
        let prev = self.ngram.cfg.size - 1;
        history.extend_from_slice(ids);
        history.drain(..history.len().saturating_sub(prev));
        history
    }

    fn gate_conv(
        &self,
        hidden: &MlxArray,
        emb: &MlxArray,
        b: usize,
        s: usize,
        st: &mut PleState,
    ) -> R<MlxArray> {
        let hc_dim = self.hc * self.d;
        let key = self.norm_key.forward(&self.key_proj.forward(emb)?)?;
        let key = reshape(&key, &[b, s, self.hc, self.d])?;
        let value = self.value_proj.forward(emb)?;
        let query = reshape(&self.norm_query.forward(hidden)?, &[b, s, self.hc, self.d])?;

        let gate = key.multiply(&query)?.sum(&[3], true)?;
        let gate = gate.divide_scalar((self.d as f64).sqrt() as f32)?;
        let gate = gate
            .abs()?
            .maximum_scalar(1e-6)?
            .sqrt()?
            .multiply(&gate.sign()?)?;
        let gated = gate
            .sigmoid()?
            .multiply(&reshape(&value, &[b, s, 1, self.d])?)?;
        let gated = reshape(&gated, &[b, s, hc_dim])?;

        let conv_in = self.norm_conv.forward(&gated)?;
        let conv_state = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[b, self.state_len, hc_dim], dtype_of(&gated)?)?,
        };
        let full = tachyon_mlx::concatenate(&[&conv_state, &conv_in], 1)?;
        if super::rows::recording() {
            let recorded = full.try_clone()?;
            let state_len = self.state_len;
            super::rows::with_ple(|t| {
                t.full = Some(recorded);
                t.state_len = state_len;
            });
        }
        st.conv = Some(keep_last(&full, self.state_len)?);
        let conv = full
            .conv1d(&self.conv, 1, 0, self.dilation as i32, hc_dim as i32)?
            .silu()?;
        gated.add(&conv)
    }
}

/// The token of one decode position: host ids, or a one-element u32 array
/// that may still be on the device.
#[derive(Clone, Copy)]
pub(crate) enum StepToken<'a> {
    Host(&'a [u32]),
    Device(&'a MlxArray),
}

/// One decoder layer: PLE, then the mixer half and the MLP half, each through
/// its own `GatedResidual`.
pub struct DecoderLayer {
    /// The layer's index in the stack (`usize::MAX` for the MTP head's): the
    /// DFlash capture names layers by it.
    pub(crate) index: usize,
    pub ple: Option<PleLayer>,
    pub attn_hyper: GatedResidual,
    pub mixer: Mixer,
    pub mlp_hyper: GatedResidual,
    pub mlp: Moe,
    /// Set at load when the fused kernels reproduce the MoE block.
    pub(crate) mlp_fused: bool,
    /// Set by [`super::Model::set_ablation`]: projected out of both sublayer
    /// outputs before they enter the hyper-connection injection.
    pub ablation: Option<LayerAblation>,
}

/// How [`DecoderLayer::forward_fused_step`] runs a cached switch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MoeStep {
    Plain,
    Sync,
    Spec,
}

pub enum Mixer {
    Linear(GatedDeltaNet),
    Full(Attention),
}

/// The hyper-connection streams between fused layers: `hyper` plus an
/// injection `(x, inject)` that has not been added yet.
#[derive(Clone)]
pub(crate) struct HyperState {
    pub hyper: MlxArray,
    pub pending: Option<(MlxArray, MlxArray)>,
}

impl DecoderLayer {
    pub fn load(l: &Loader, index: usize, cfg: &Qwen4Config) -> R<Self> {
        let name = format!("model.layers.{index}");
        let layer_type = cfg
            .layer_types
            .get(index)
            .copied()
            .ok_or_else(|| Error::InvalidConfig(format!("no layer type for layer {index}")))?;
        let mixer = match layer_type {
            LayerType::LinearAttention => {
                Mixer::Linear(GatedDeltaNet::load(l, &format!("{name}.linear_attn"), cfg)?)
            }
            LayerType::FullAttention => {
                Mixer::Full(Attention::load(l, &format!("{name}.self_attn"), cfg)?)
            }
        };
        let ple = match cfg.ple_at(index) {
            Some(ple) => Some(PleLayer::load(l, &format!("{name}.ple"), cfg, ple)?),
            None => None,
        };
        let mlp = Moe::load(l, &format!("{name}.mlp"), cfg, index)?;
        Ok(Self {
            index,
            ple,
            attn_hyper: GatedResidual::load(
                l,
                &format!("{name}.attn_hyper_connection"),
                cfg,
                true,
            )?,
            mixer,
            mlp_hyper: GatedResidual::load(l, &format!("{name}.mlp_hyper_connection"), cfg, true)?,
            mlp_fused: moe_supported(&mlp),
            mlp,
            ablation: None,
        })
    }

    /// Project the attention (or linear-attention) output when an ablation is
    /// loaded; the identity otherwise. Takes the array by value, so the identity
    /// path does not copy it.
    fn ablate_attn(&self, x: MlxArray) -> R<MlxArray> {
        match &self.ablation {
            Some(ablation) => ablation.attn(&x),
            None => Ok(x),
        }
    }

    /// [`Self::ablate_attn`] for the MLP (or MoE) output.
    fn ablate_mlp(&self, x: MlxArray) -> R<MlxArray> {
        match &self.ablation {
            Some(ablation) => ablation.mlp(&x),
            None => Ok(x),
        }
    }

    pub fn forward(&self, h: &MlxArray, ids: &[u32], b: usize, s: usize) -> R<MlxArray> {
        self.forward_cached(h, ids, b, s, &mut self.empty_cache(), 0)
    }

    /// A fresh per-layer cache, `None` in the slots this layer does not use.
    fn empty_cache(&self) -> LayerCache {
        LayerCache {
            kv: matches!(self.mixer, Mixer::Full(_)).then(KvCache::default),
            gdn: matches!(self.mixer, Mixer::Linear(_)).then(GdnState::default),
            ple: self.ple.as_ref().map(|_| PleState::default()),
        }
    }

    /// One cached forward; `offset` is the number of tokens already consumed.
    pub fn forward_cached(
        &self,
        h: &MlxArray,
        ids: &[u32],
        b: usize,
        s: usize,
        cache: &mut LayerCache,
        offset: usize,
    ) -> R<MlxArray> {
        let h = match &self.ple {
            Some(ple) => h.add(&ple.forward_cached(
                h,
                ids,
                b,
                s,
                cache.ple.as_mut().expect("PLE layer has a PLE cache"),
            )?)?,
            None => h.try_clone()?,
        };
        let (x, inject) = self.attn_hyper.forward(&h, b, s)?;
        super::dflash::put_aux(self.index, &x);
        let x = match &self.mixer {
            Mixer::Linear(gdn) => gdn.forward_cached(
                &x,
                b,
                s,
                cache.gdn.as_mut().expect("linear layer has a GDN cache"),
            )?,
            Mixer::Full(attn) => attn.forward_cached(
                &x,
                b,
                s,
                cache.kv.as_mut().expect("full layer has a KV cache"),
                offset,
            )?,
        };
        let x = self.ablate_attn(x)?;
        crate::probe::tap(self.mixer_point(), &x);
        let after_attn = inject_hyper(&h, &x, &inject.expect("layer mixer has inject"), b, s)?;
        let after_attn = crate::probe::edit("resid_mid", after_attn)?;
        crate::probe::tap("resid_mid", &after_attn);
        let (x, inject) = self.mlp_hyper.forward(&after_attn, b, s)?;
        let x = self.mlp.forward(&x, b, s)?;
        let x = self.ablate_mlp(x)?;
        crate::probe::tap("moe_out", &x);
        let out = inject_hyper(
            &after_attn,
            &x,
            &inject.expect("layer mixer has inject"),
            b,
            s,
        )?;
        let out = crate::probe::edit("resid_post", out)?;
        crate::probe::tap("resid_post", &out);
        Ok(out)
    }

    fn mixer_point(&self) -> &'static str {
        match self.mixer {
            Mixer::Linear(_) => "gdn_out",
            Mixer::Full(_) => "attn_out",
        }
    }

    /// One cached decode position (`b == s == 1`) through the fused kernels.
    /// Bit-identical to [`Self::forward_cached`]; the MLP half's injection is
    /// left pending so the next mixer's norm kernel applies it.
    pub(crate) fn forward_fused(
        &self,
        fused: &Fused,
        state: HyperState,
        token: StepToken<'_>,
        cache: &mut LayerCache,
        offset: usize,
    ) -> R<HyperState> {
        let (state, _) = self.forward_fused_step(fused, state, token, cache, offset, MoeStep::Plain)?;
        Ok(state)
    }

    /// [`Self::forward_fused`] with the routed experts of a cached switch read
    /// from its slot arena through the fused kernels: `Sync` resolves the
    /// routing on the host first, `Spec` remaps it on the device and returns
    /// the routed ids for the caller to verify (see `moe_cache::fused_step`).
    /// `Plain`, or a switch without a cache, runs the layer as before.
    pub(crate) fn forward_fused_step(
        &self,
        fused: &Fused,
        state: HyperState,
        token: StepToken<'_>,
        cache: &mut LayerCache,
        offset: usize,
        moe: MoeStep,
    ) -> R<(HyperState, Option<MlxArray>)> {
        let (h, normed) = match (&self.ple, state.pending) {
            (None, Some((x, inject))) => {
                fused.inject_norm(&self.attn_hyper, &state.hyper, &x, &inject)?
            }
            (None, None) => {
                let normed = fused.norm(&self.attn_hyper, &state.hyper)?;
                (state.hyper, normed)
            }
            (Some(ple), pending) => {
                let h = match pending {
                    Some((x, inject)) => inject_hyper(&state.hyper, &x, &inject, 1, 1)?,
                    None => state.hyper,
                };
                let st = cache.ple.as_mut().expect("PLE layer has a PLE cache");
                let added = match token {
                    StepToken::Host(ids) => ple.forward_cached(&h, ids, 1, 1, st)?,
                    StepToken::Device(token) => ple.forward_device(fused, &h, token, st)?,
                };
                let h = h.add(&added)?;
                let normed = fused.norm(&self.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = fused.mix(&self.attn_hyper, &normed)?;
        super::dflash::put_aux(self.index, &x);
        let x = match &self.mixer {
            Mixer::Linear(gdn) => {
                let st = cache.gdn.as_mut().expect("linear layer has a GDN cache");
                let recurrent_f32 = st
                    .recurrent
                    .as_ref()
                    .is_none_or(|state| state.dtype() == "float32");
                if gdn.fused && recurrent_f32 {
                    gdn.forward_fused(fused, &x, st)?
                } else {
                    gdn.forward_cached(&x, 1, 1, st)?
                }
            }
            Mixer::Full(attn) => attn.forward_cached(
                &x,
                1,
                1,
                cache.kv.as_mut().expect("full layer has a KV cache"),
                offset,
            )?,
        };
        let x = self.ablate_attn(x)?;
        let (after_attn, normed) = fused.inject_norm(&self.mlp_hyper, &h, &x, &inject)?;
        let (x, inject) = fused.mix(&self.mlp_hyper, &normed)?;
        let cached = match moe {
            MoeStep::Plain => None,
            MoeStep::Sync | MoeStep::Spec => self.mlp.switch.cache.as_ref(),
        };
        let (x, ids) = if self.mlp_fused {
            (fused.moe(&self.mlp, &x)?, None)
        } else if let Some(cached) = cached {
            super::moe_cache::fused_step(fused, &self.mlp, cached, &x, moe == MoeStep::Spec)?
        } else {
            (self.mlp.forward(&x, 1, 1)?, None)
        };
        let x = self.ablate_mlp(x)?;
        Ok((
            HyperState {
                hyper: after_attn,
                pending: Some((x, inject)),
            },
            ids,
        ))
    }

    /// [`Self::forward_cached`] for a run of positions with the mixers fused:
    /// bit-identical to it; the MLP half's injection is left pending as in
    /// [`Self::forward_fused`].
    pub(crate) fn forward_rows(
        &self,
        fused: &Fused,
        state: HyperState,
        ids: &[u32],
        b: usize,
        s: usize,
        cache: &mut LayerCache,
        offset: usize,
    ) -> R<HyperState> {
        let (h, normed) = match (&self.ple, state.pending) {
            (None, Some((x, inject))) => {
                fused.inject_norm(&self.attn_hyper, &state.hyper, &x, &inject)?
            }
            (None, None) => {
                let normed = fused.norm(&self.attn_hyper, &state.hyper)?;
                (state.hyper, normed)
            }
            (Some(ple), pending) => {
                let h = match pending {
                    Some((x, inject)) => inject_hyper(&state.hyper, &x, &inject, b, s)?,
                    None => state.hyper,
                };
                let st = cache.ple.as_mut().expect("PLE layer has a PLE cache");
                let h = if ab::on(ab::PLE) {
                    h
                } else {
                    h.add(&ple.forward_cached(&h, ids, b, s, st)?)?
                };
                let normed = fused.norm(&self.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = fused.mix_rows(&self.attn_hyper, &normed)?;
        super::dflash::put_aux(self.index, &x);
        super::profile::stage("pre", &[&h, &x, &inject])?;
        let x = match &self.mixer {
            Mixer::Linear(gdn) => gdn.forward_rows(
                fused,
                &x,
                b,
                s,
                cache.gdn.as_mut().expect("linear layer has a GDN cache"),
            )?,
            Mixer::Full(attn) => attn.forward_cached(
                &x,
                b,
                s,
                cache.kv.as_mut().expect("full layer has a KV cache"),
                offset,
            )?,
        };
        let x = self.ablate_attn(x)?;
        super::profile::stage(
            match &self.mixer {
                Mixer::Linear(_) => "gdn",
                Mixer::Full(_) => "attn",
            },
            &[&x],
        )?;
        let (after_attn, normed) = fused.inject_norm(&self.mlp_hyper, &h, &x, &inject)?;
        let (x, inject) = fused.mix_rows(&self.mlp_hyper, &normed)?;
        super::profile::stage("mid", &[&after_attn, &x, &inject])?;
        let x = self.mlp.forward(&x, b, s)?;
        let x = self.ablate_mlp(x)?;
        super::profile::stage("moe", &[&x])?;
        Ok(HyperState {
            hyper: after_attn,
            pending: Some((x, inject)),
        })
    }

    /// Whether [`Self::forward_fused`] reproduces this layer.
    pub(crate) fn fused_supported(&self) -> bool {
        mixer_supported(&self.attn_hyper) && mixer_supported(&self.mlp_hyper)
    }

    /// Whether [`Self::forward_fused`] accepts a [`StepToken::Device`].
    pub(crate) fn device_token_supported(&self) -> bool {
        self.ple
            .as_ref()
            .is_none_or(|ple| ngram_supported(&ple.ngram.cfg))
    }

    /// Run only the attention mixer on a captured input; parity debugging.
    pub fn mixer_output(&self, x: &MlxArray, b: usize, s: usize) -> R<MlxArray> {
        match &self.mixer {
            Mixer::Linear(gdn) => gdn.forward(x, b, s),
            Mixer::Full(attn) => attn.forward(x, b, s),
        }
    }

    /// `(after attention, after MLP)`; parity debugging only.
    pub fn forward_stages(
        &self,
        h: &MlxArray,
        ids: &[u32],
        b: usize,
        s: usize,
    ) -> R<(MlxArray, MlxArray)> {
        let h = match &self.ple {
            Some(ple) => h.add(&ple.forward(h, ids, b, s)?)?,
            None => h.try_clone()?,
        };
        let (x, inject) = self.attn_hyper.forward(&h, b, s)?;
        let x = match &self.mixer {
            Mixer::Linear(gdn) => gdn.forward(&x, b, s)?,
            Mixer::Full(attn) => attn.forward(&x, b, s)?,
        };
        let x = self.ablate_attn(x)?;
        let after_attn = inject_hyper(&h, &x, &inject.expect("layer mixer has inject"), b, s)?;
        let (x, inject) = self.mlp_hyper.forward(&after_attn, b, s)?;
        let x = self.mlp.forward(&x, b, s)?;
        let x = self.ablate_mlp(x)?;
        let after_mlp = inject_hyper(
            &after_attn,
            &x,
            &inject.expect("layer mixer has inject"),
            b,
            s,
        )?;
        Ok((after_attn, after_mlp))
    }
}

static PLE_GATHER_COUNTING: AtomicBool = AtomicBool::new(false);
static PLE_GATHER_NS: AtomicU64 = AtomicU64::new(0);
static PLE_GATHER_ROWS: AtomicU64 = AtomicU64::new(0);

/// Count the time and rows of host PLE n-gram gathers (prefill tracing). Off
/// by default; off, a gather only reads this flag.
pub fn set_ple_gather_counting(on: bool) {
    PLE_GATHER_COUNTING.store(on, Ordering::Relaxed);
}

/// Nanoseconds spent in host PLE gathers and rows gathered since the last
/// call, process-wide.
pub fn take_ple_gather_counts() -> (u64, u64) {
    (
        PLE_GATHER_NS.swap(0, Ordering::Relaxed),
        PLE_GATHER_ROWS.swap(0, Ordering::Relaxed),
    )
}
