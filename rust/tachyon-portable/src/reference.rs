//! The reference: every operation of the forward pass in plain Rust on host
//! slices, f32 accumulation, threads via rayon. It defines the numerics that
//! accelerated kernel sets and devices are compared against, and it is the
//! body of every [`crate::Device`] default.

use rayon::prelude::*;
use tachyon_core::Error;

use crate::device::{Act, ConvShape, ExpertBank};
use crate::kernels::{Attention, Gdn, Linear, QuantWeights, Weights};
use crate::weights::load_f32;

const SERIAL_WORK: usize = 1 << 15;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let ((ac, at), (bc, bt)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = at.iter().zip(bt).map(|(x, y)| x * y).sum();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn chunk_len(items: usize, work: usize) -> usize {
    if work < SERIAL_WORK {
        return items.max(1);
    }
    let threads = rayon::current_num_threads().max(1);
    (items / (threads * 4)).max(8)
}

#[inline]
fn unpack(row: &[u8], bits: u32, j: usize) -> u32 {
    let bit = j * bits as usize;
    (row[bit / 8] as u32 >> (bit % 8)) & ((1u32 << bits) - 1)
}

/// Row `r` of `w` as f32: `out: [w.cols]`.
pub fn dequant_row(w: &Linear, r: usize, out: &mut [f32]) {
    let k = w.cols;
    assert_eq!(out.len(), k);
    match &w.weights {
        Weights::Quantized(q) => {
            let row_bytes = k * q.bits as usize / 8;
            let packed = &q.packed.as_slice()[r * row_bytes..(r + 1) * row_bytes];
            let groups = k / q.group;
            let (s, b) = (q.scales.bytes.as_slice(), q.biases.bytes.as_slice());
            for g in 0..groups {
                let scale = load_f32(q.scales.dtype, s, r * groups + g);
                let bias = load_f32(q.biases.dtype, b, r * groups + g);
                let start = g * q.group;
                for (j, o) in out[start..start + q.group].iter_mut().enumerate() {
                    *o = unpack(packed, q.bits, start + j) as f32 * scale + bias;
                }
            }
        }
        Weights::Dense(f) => {
            let raw = f.bytes.as_slice();
            for (j, o) in out.iter_mut().enumerate() {
                *o = load_f32(f.dtype, raw, r * k + j);
            }
        }
    }
}

fn q4_row_dot(q: &QuantWeights, k: usize, n: usize, x: &[f32], xsum: &[f32]) -> f32 {
    let row_bytes = k / 2;
    let packed = &q.packed.as_slice()[n * row_bytes..(n + 1) * row_bytes];
    let groups = k / q.group;
    let (s, b) = (q.scales.bytes.as_slice(), q.biases.bytes.as_slice());
    let mut acc = 0f32;
    for g in 0..groups {
        let qb = &packed[g * q.group / 2..(g + 1) * q.group / 2];
        let xg = &x[g * q.group..(g + 1) * q.group];
        let mut d = [0f32; 8];
        for (c, xs) in qb.as_chunks::<4>().0.iter().zip(xg.as_chunks::<8>().0) {
            for i in 0..4 {
                d[2 * i] += (c[i] & 15) as f32 * xs[2 * i];
                d[2 * i + 1] += (c[i] >> 4) as f32 * xs[2 * i + 1];
            }
        }
        let scale = load_f32(q.scales.dtype, s, n * groups + g);
        let bias = load_f32(q.biases.dtype, b, n * groups + g);
        acc += scale * d.iter().sum::<f32>() + bias * xsum[g];
    }
    acc
}

/// `y[r] = W x[r]`: `x: [rows, w.cols]`, `y: [rows, w.rows]`.
pub fn linear(w: &Linear, x: &[f32], rows: usize, y: &mut [f32]) {
    let (n, k) = (w.rows, w.cols);
    assert_eq!(x.len(), rows * k, "linear input");
    assert_eq!(y.len(), rows * n, "linear output");
    let chunk = chunk_len(n, n * k * rows);

    if rows == 1
        && let Weights::Quantized(q) = &w.weights
        && q.bits == 4
        && q.group.is_multiple_of(8)
    {
        let xsum: Vec<f32> = x.chunks_exact(q.group).map(|g| g.iter().sum()).collect();
        let run = |(ci, out): (usize, &mut [f32])| {
            for (i, o) in out.iter_mut().enumerate() {
                *o = q4_row_dot(q, k, ci * chunk + i, x, &xsum);
            }
        };
        if chunk >= n {
            run((0, y));
        } else {
            y.par_chunks_mut(chunk).enumerate().for_each(run);
        }
        return;
    }

    let mut yt = vec![0f32; n * rows];
    let run = |(ci, out): (usize, &mut [f32])| {
        let mut wrow = vec![0f32; k];
        for (i, o) in out.chunks_mut(rows).enumerate() {
            dequant_row(w, ci * chunk + i, &mut wrow);
            for (r, v) in o.iter_mut().enumerate() {
                *v = dot(&wrow, &x[r * k..(r + 1) * k]);
            }
        }
    };
    if chunk >= n {
        run((0, &mut yt));
    } else {
        yt.par_chunks_mut(chunk * rows).enumerate().for_each(run);
    }
    for (i, col) in yt.chunks_exact(rows).enumerate() {
        for (r, v) in col.iter().enumerate() {
            y[r * n + i] = *v;
        }
    }
}

pub fn attention(a: &Attention<'_>, out: &mut [f32]) {
    let hd = a.head_dim;
    assert_eq!(a.q.len(), a.rows * a.heads * hd, "attention q");
    assert_eq!(out.len(), a.q.len(), "attention out");
    let stride = a.kv_heads * hd;
    assert!(a.k.len() >= (a.offset + a.rows) * stride, "attention cache");
    let group = a.heads / a.kv_heads;
    let run = |(idx, o): (usize, &mut [f32])| {
        let (r, h) = (idx / a.heads, idx % a.heads);
        let kv = h / group;
        let q = &a.q[idx * hd..(idx + 1) * hd];
        let upto = a.offset + r + 1;
        let mut scores: Vec<f32> = (0..upto)
            .map(|t| dot(q, &a.k[t * stride + kv * hd..][..hd]) * a.scale)
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in &mut scores {
            *s = (*s - max).exp();
            sum += *s;
        }
        o.fill(0.0);
        for (t, s) in scores.iter().enumerate() {
            let p = s / sum;
            for (oi, vi) in o.iter_mut().zip(&a.v[t * stride + kv * hd..][..hd]) {
                *oi += p * vi;
            }
        }
    };
    if a.rows * a.heads * (a.offset + a.rows) * hd < SERIAL_WORK {
        out.chunks_mut(hd).enumerate().for_each(run);
    } else {
        out.par_chunks_mut(hd).enumerate().for_each(run);
    }
}

pub fn gdn(g: Gdn<'_>) {
    let Gdn {
        state,
        q,
        k,
        v,
        decay,
        beta,
        out,
        tokens,
        k_heads,
        v_heads,
        k_dim,
        v_dim,
    } = g;
    assert_eq!(state.len(), v_heads * v_dim * k_dim, "gdn state");
    assert_eq!(q.len(), tokens * k_heads * k_dim, "gdn q");
    assert_eq!(v.len(), tokens * v_heads * v_dim, "gdn v");
    assert_eq!(out.len(), v.len(), "gdn out");
    let rep = v_heads / k_heads;
    for t in 0..tokens {
        let qt = &q[t * k_heads * k_dim..(t + 1) * k_heads * k_dim];
        let kt = &k[t * k_heads * k_dim..(t + 1) * k_heads * k_dim];
        let vt = &v[t * v_heads * v_dim..(t + 1) * v_heads * v_dim];
        let ot = &mut out[t * v_heads * v_dim..(t + 1) * v_heads * v_dim];
        let run = |(h, (s, o)): (usize, (&mut [f32], &mut [f32]))| {
            let kh = h / rep;
            let kv = &kt[kh * k_dim..(kh + 1) * k_dim];
            let qv = &qt[kh * k_dim..(kh + 1) * k_dim];
            let gt = decay[t * v_heads + h];
            let bt = beta[t * v_heads + h];
            for (i, row) in s.chunks_exact_mut(k_dim).enumerate() {
                for x in row.iter_mut() {
                    *x *= gt;
                }
                let delta = (vt[h * v_dim + i] - dot(row, kv)) * bt;
                for (x, kk) in row.iter_mut().zip(kv) {
                    *x += delta * kk;
                }
                o[i] = dot(row, qv);
            }
        };
        if v_heads * v_dim * k_dim < SERIAL_WORK {
            state
                .chunks_mut(v_dim * k_dim)
                .zip(ot.chunks_mut(v_dim))
                .enumerate()
                .for_each(run);
        } else {
            state
                .par_chunks_mut(v_dim * k_dim)
                .zip(ot.par_chunks_mut(v_dim))
                .enumerate()
                .for_each(run);
        }
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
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

fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Sigmoid => sigmoid(x),
        Act::Silu => silu(x),
    }
}

fn rms_factor(x: &[f32], eps: f32) -> f32 {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (ms + eps).sqrt()
}

/// `x <- rms_norm(x) * w` over every `group`-wide slice of `x`; `w` spans a
/// whole number of groups and repeats along `x`.
pub fn rms_norm(x: &mut [f32], w: &[f32], group: usize, eps: f32) {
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
pub fn l2_norm(x: &mut [f32], group: usize, scale: f32) {
    for g in x.chunks_exact_mut(group) {
        let f = scale / (g.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        for v in g.iter_mut() {
            *v *= f;
        }
    }
}

/// Non-traditional RoPE on the first `2 * inv_freq.len()` lanes of each head
/// of `x: [rows, heads, head_dim]`.
pub fn rope(
    x: &mut [f32],
    inv_freq: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    offset: usize,
) {
    assert_eq!(x.len(), rows * heads * head_dim, "rope input");
    let half = inv_freq.len();
    for r in 0..rows {
        let pos = (offset + r) as f32;
        for (i, f) in inv_freq.iter().enumerate() {
            let (s, co) = (pos * f).sin_cos();
            for h in 0..heads {
                let base = (r * heads + h) * head_dim;
                let (x1, x2) = (x[base + i], x[base + half + i]);
                x[base + i] = x1 * co - x2 * s;
                x[base + half + i] = x1 * s + x2 * co;
            }
        }
    }
}

/// Every row of `x: [rows, sum(widths)]` cut into `[rows, widths[i]]`.
pub fn split(x: &[f32], rows: usize, widths: &[usize]) -> Vec<Vec<f32>> {
    let width: usize = widths.iter().sum();
    assert_eq!(x.len(), rows * width, "split input");
    let mut out: Vec<Vec<f32>> = widths
        .iter()
        .map(|w| Vec::with_capacity(rows * w))
        .collect();
    for row in x.chunks_exact(width) {
        let mut at = 0;
        for (o, &w) in out.iter_mut().zip(widths) {
            o.extend_from_slice(&row[at..at + w]);
            at += w;
        }
    }
    out
}

pub fn add(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "add");
    for (a, b) in dst.iter_mut().zip(src) {
        *a += b;
    }
}

pub fn mul_act(x: &mut [f32], gate: &[f32], a: Act) {
    assert_eq!(x.len(), gate.len(), "gate");
    for (o, g) in x.iter_mut().zip(gate) {
        *o *= act(a, *g);
    }
}

/// See [`crate::Device::hc_gates`].
pub fn hc_gates(
    down: &[f32],
    rows: usize,
    lowrank: usize,
    hc: usize,
    combine: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let dn = lowrank + if combine { hc } else { 0 };
    assert_eq!(down.len(), rows * dn, "hyper-connection down");
    let mut low = vec![0f32; rows * lowrank];
    for r in 0..rows {
        for j in 0..lowrank {
            low[r * lowrank + j] = silu(down[r * dn + j] / hc as f32);
        }
    }
    let inject = combine.then(|| {
        let mut inject = vec![0f32; rows * hc];
        for r in 0..rows {
            for s in 0..hc {
                inject[r * hc + s] = 2.0 * sigmoid(down[r * dn + lowrank + s] / hc as f32);
            }
        }
        inject
    });
    (low, inject)
}

/// See [`crate::Device::hc_mix`].
pub fn hc_mix(up: &[f32], normed: &[f32], rows: usize, hc: usize, d: usize) -> Vec<f32> {
    let width = hc * d;
    assert_eq!(up.len(), rows * width, "hyper-connection up");
    assert_eq!(normed.len(), rows * width, "hyper-connection streams");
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
    mixed
}

/// See [`crate::Device::hc_inject`].
pub fn hc_inject(h: &mut [f32], x: &[f32], inject: &[f32], rows: usize, hc: usize, d: usize) {
    assert_eq!(h.len(), rows * hc * d, "hyper-connection streams");
    assert_eq!(x.len(), rows * d, "hyper-connection input");
    assert_eq!(inject.len(), rows * hc, "hyper-connection injection");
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

/// See [`crate::Device::gated_add`].
pub fn gated_add(acc: &mut [f32], x: &[f32], gate: &[f32], rows: usize, d: usize) {
    assert_eq!(acc.len(), rows * d, "gated add");
    assert_eq!(x.len(), rows * d, "gated add input");
    assert_eq!(gate.len(), rows, "gated add gate");
    for r in 0..rows {
        let w = sigmoid(gate[r]);
        for i in 0..d {
            acc[r * d + i] += w * x[r * d + i];
        }
    }
}

/// Depthwise causal conv: `input: [len, channels]`, `w: [channels, taps]`,
/// output row `t` reads input rows `t + j * dilation`.
fn depthwise(input: &[f32], w: &[f32], s: &ConvShape) -> Vec<f32> {
    let ch = s.channels;
    let mut out = vec![0f32; s.rows * ch];
    for t in 0..s.rows {
        let o = &mut out[t * ch..(t + 1) * ch];
        for j in 0..s.taps {
            let at = t + j * s.dilation;
            let src = &input[at * ch..(at + 1) * ch];
            for c in 0..ch {
                o[c] += src[c] * w[c * s.taps + j];
            }
        }
    }
    out
}

/// See [`crate::Device::conv_silu`].
pub fn conv_silu(state: &mut Vec<f32>, x: &[f32], w: &[f32], s: &ConvShape) -> Vec<f32> {
    let keep = s.state_len();
    assert_eq!(state.len(), keep, "conv state");
    assert_eq!(x.len(), s.rows * s.channels, "conv input");
    assert_eq!(w.len(), s.channels * s.taps, "conv weights");
    let mut full = std::mem::take(state);
    full.extend_from_slice(x);
    let mut out = depthwise(&full, w, s);
    for v in &mut out {
        *v = silu(*v);
    }
    *state = full.split_off(full.len() - keep);
    out
}

/// See [`crate::Device::gdn_gates`].
pub fn gdn_gates(
    b: &[f32],
    a: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    rows: usize,
    heads: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(b.len(), rows * heads, "gdn beta input");
    assert_eq!(a.len(), rows * heads, "gdn decay input");
    let mut beta = vec![0f32; rows * heads];
    let mut decay = vec![0f32; rows * heads];
    for r in 0..rows {
        for h in 0..heads {
            let i = r * heads + h;
            beta[i] = sigmoid(b[i]);
            decay[i] = (-a_log[h].exp() * softplus(a[i] + dt_bias[h])).exp();
        }
    }
    (beta, decay)
}

/// See [`crate::Device::ple_gate`].
pub fn ple_gate(
    key: &[f32],
    query: &[f32],
    value: &[f32],
    rows: usize,
    hc: usize,
    d: usize,
) -> Vec<f32> {
    let width = hc * d;
    assert_eq!(key.len(), rows * width, "ple key");
    assert_eq!(query.len(), rows * width, "ple query");
    assert_eq!(value.len(), rows * d, "ple value");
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
    gated
}

/// The routed experts (see [`crate::Device::moe`]): routing on the host,
/// then each chosen expert once over the rows that chose it, through
/// `linear`.
pub fn moe(
    bank: &ExpertBank,
    x: &[f32],
    rows: usize,
    linear: impl Fn(&Linear, &[f32], usize) -> Result<Vec<f32>, Error>,
) -> Result<Vec<f32>, Error> {
    let (ne, d, top) = (bank.experts(), bank.hidden(), bank.top_k);
    assert_eq!(x.len(), rows * d, "moe input");
    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
    let mut logits = vec![0f32; ne];
    let mut order: Vec<usize> = (0..ne).collect();
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        for (e, l) in logits.iter_mut().enumerate() {
            *l = dot(&bank.router[e * d..(e + 1) * d], xr);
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
        let gate = linear(&bank.gate[e], &xe, n)?;
        let mut mid = linear(&bank.up[e], &xe, n)?;
        mul_act(&mut mid, &gate, Act::Silu);
        let ye = linear(&bank.down[e], &mid, n)?;
        for (i, &(r, w)) in members.iter().enumerate() {
            for (o, v) in acc[r * d..(r + 1) * d]
                .iter_mut()
                .zip(&ye[i * d..(i + 1) * d])
            {
                *o += w * v;
            }
        }
    }
    Ok(acc)
}
