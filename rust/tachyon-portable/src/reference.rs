//! The reference: every operation of the forward pass in plain Rust on host
//! slices, f32 accumulation, threads via rayon. It defines the numerics that
//! accelerated kernel sets and devices are compared against, and it is the
//! body of every [`crate::Device`] default.

use rayon::prelude::*;
use tachyon_core::Error;

use crate::device::{Act, ConvShape, ExpertBank};
use crate::kernels::{Attention, Gdn, Linear, LinearJob, QuantWeights, Weights};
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
        Weights::Gguf(g) => {
            let bs = g.ty.block_size() as usize;
            let bb = g.ty.block_bytes() as usize;
            let row_bytes = (k / bs) * bb;
            let raw = &g.bytes.as_slice()[r * row_bytes..(r + 1) * row_bytes];
            tachyon_formats::dequantize_row_into(g.ty, raw, out)
                .expect("GGUF weight dimensions were validated at load");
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
    linears(&mut [LinearJob { w, x, rows, y }]);
}

/// Independent linears in one parallel region (see [`schedule`]); each
/// output is computed exactly as [`linear`] computes it alone.
pub fn linears(jobs: &mut [LinearJob<'_>]) {
    schedule(jobs, q4_sums, |w, x, rows, sums, first, out| {
        weight_rows(w, x, rows, sums.as_deref(), first, out)
    });
}

/// Group sums of a one-row input to a 4-bit linear, for [`q4_row_dot`].
fn q4_sums(w: &Linear, x: &[f32], rows: usize) -> Option<Vec<f32>> {
    match &w.weights {
        Weights::Quantized(q) if rows == 1 && q.bits == 4 && q.group.is_multiple_of(8) => {
            Some(x.chunks_exact(q.group).map(|g| g.iter().sum()).collect())
        }
        _ => None,
    }
}

/// Outputs of weight rows `first..` for every input row, transposed:
/// `out: [n, rows]`.
pub(crate) fn weight_rows(
    w: &Linear,
    x: &[f32],
    rows: usize,
    sums: Option<&[f32]>,
    first: usize,
    out: &mut [f32],
) {
    let k = w.cols;
    if let (Some(xsum), Weights::Quantized(q)) = (sums, &w.weights) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = q4_row_dot(q, k, first + i, x, xsum);
        }
        return;
    }
    let mut wrow = vec![0f32; k];
    for (i, o) in out.chunks_mut(rows).enumerate() {
        dequant_row(w, first + i, &mut wrow);
        for (r, v) in o.iter_mut().enumerate() {
            *v = dot(&wrow, &x[r * k..(r + 1) * k]);
        }
    }
}

/// Run `jobs` as one parallel region: the output rows of every job are cut
/// into chunks and all chunks go to rayon together, so the many small linears
/// of a MoE step pay for one fork-join, not one each. `prep` runs once per
/// job (to sum or quantize its input); `fill(w, x, rows, prep, first, out)`
/// writes the outputs of weight rows `first..` transposed, `out: [n, rows]`.
pub fn schedule<P: Sync>(
    jobs: &mut [LinearJob<'_>],
    prep: impl Fn(&Linear, &[f32], usize) -> P + Sync,
    fill: impl Fn(&Linear, &[f32], usize, &P, usize, &mut [f32]) + Sync,
) {
    for j in jobs.iter() {
        assert_eq!(j.x.len(), j.rows * j.w.cols, "linear input");
        assert_eq!(j.y.len(), j.rows * j.w.rows, "linear output");
    }
    let meta: Vec<(&Linear, &[f32], usize)> = jobs.iter().map(|j| (j.w, j.x, j.rows)).collect();
    let preps: Vec<P> = meta.iter().map(|&(w, x, rows)| prep(w, x, rows)).collect();
    let work: usize = meta.iter().map(|(w, _, rows)| w.rows * w.cols * rows).sum();
    let threads = rayon::current_num_threads().max(1);
    let target = (work / (threads * 4)).max(SERIAL_WORK);
    let mut temps: Vec<Vec<f32>> = meta
        .iter()
        .map(|(w, _, rows)| {
            if *rows > 1 {
                vec![0f32; rows * w.rows]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut items: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (ji, (job, temp)) in jobs.iter_mut().zip(temps.iter_mut()).enumerate() {
        let (w, _, rows) = meta[ji];
        let out: &mut [f32] = if rows > 1 { temp } else { &mut *job.y };
        let per_row = (w.cols * rows).max(1);
        let chunk = (target / per_row).clamp(8, w.rows.max(8));
        for (ci, c) in out.chunks_mut(chunk * rows).enumerate() {
            items.push((ji, ci * chunk, c));
        }
    }
    let run = |(ji, first, out): (usize, usize, &mut [f32])| {
        let (w, x, rows) = meta[ji];
        fill(w, x, rows, &preps[ji], first, out);
    };
    if work < SERIAL_WORK || items.len() == 1 {
        items.into_iter().for_each(run);
    } else {
        items.into_par_iter().for_each(run);
    }
    for (job, temp) in jobs.iter_mut().zip(&temps) {
        if job.rows > 1 {
            let n = job.w.rows;
            for (i, col) in temp.chunks_exact(job.rows).enumerate() {
                for (r, v) in col.iter().enumerate() {
                    job.y[r * n + i] = *v;
                }
            }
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

// Match dot's eight independent sums. Each pass consumes the updated
// values immediately instead of streaming the recurrent state twice.
#[inline]
fn gdn_row(
    row: &mut [f32; 128],
    key: &[f32; 128],
    query: &[f32; 128],
    v: f32,
    decay: f32,
    beta: f32,
) -> f32 {
    let mut acc = [0.; 8];
    for base in 0..16 {
        for (j, total) in acc.iter_mut().enumerate() {
            let i = base * 8 + j;
            row[i] *= decay;
            *total += row[i] * key[i];
        }
    }
    let delta = (v - acc.iter().sum::<f32>()) * beta;
    let mut out = [0.; 8];
    for base in 0..16 {
        for (j, total) in out.iter_mut().enumerate() {
            let i = base * 8 + j;
            row[i] += delta * key[i];
            *total += row[i] * query[i];
        }
    }
    out.iter().sum()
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
        cyclic_heads,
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
            let kh = if cyclic_heads { h % k_heads } else { h / rep };
            let kv = &kt[kh * k_dim..(kh + 1) * k_dim];
            let qv = &qt[kh * k_dim..(kh + 1) * k_dim];
            let gt = decay[t * v_heads + h];
            let bt = beta[t * v_heads + h];
            if k_dim == 128 {
                let key = kv.try_into().unwrap();
                let query = qv.try_into().unwrap();
                for (i, row) in s.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                    o[i] = gdn_row(row, key, query, vt[h * v_dim + i], gt, bt);
                }
                return;
            }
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
/// then each chosen expert once over the rows that chose it. The gate and up
/// linears of all chosen experts go to `linears` as one batch, then their
/// down linears as another.
pub fn moe(
    bank: &ExpertBank,
    x: &[f32],
    rows: usize,
    linears: impl Fn(&mut [LinearJob<'_>]) -> Result<(), Error>,
) -> Result<Vec<f32>, Error> {
    let groups = route(bank, x, rows);
    moe_routed(bank, x, rows, &groups, linears)
}

/// The routing of [`moe`]: for each expert, the rows that chose it and their
/// weights, rows in order.
pub fn route(bank: &ExpertBank, x: &[f32], rows: usize) -> Vec<Vec<(usize, f32)>> {
    let (ne, d, top) = (bank.experts(), bank.hidden(), bank.top_k);
    assert_eq!(x.len(), rows * d, "moe input");
    let mut logits = vec![0f32; rows * ne];
    let logit = |(i, l): (usize, &mut f32)| {
        let (r, e) = (i / ne, i % ne);
        *l = dot(&bank.router[e * d..(e + 1) * d], &x[r * d..(r + 1) * d]);
    };
    if rows * ne * d < SERIAL_WORK {
        logits.iter_mut().enumerate().for_each(logit);
    } else {
        logits
            .par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each(logit);
    }
    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
    let mut order: Vec<usize> = (0..ne).collect();
    for (r, logits) in logits.chunks_exact(ne).enumerate() {
        let selected = top_experts(logits, &mut order, top);
        let max = logits[selected[0]];
        let sum: f32 = selected.iter().map(|&e| (logits[e] - max).exp()).sum();
        for &e in selected {
            groups[e].push((r, (logits[e] - max).exp() / sum));
        }
    }
    groups
}

fn top_experts<'a>(logits: &[f32], order: &'a mut [usize], top: usize) -> &'a [usize] {
    let rank = |&i: &usize, &j: &usize| logits[j].total_cmp(&logits[i]).then(i.cmp(&j));
    if top < order.len() {
        order.select_nth_unstable_by(top, rank);
    }
    order[..top].sort_unstable_by(rank);
    &order[..top]
}

#[test]
fn partial_router_ranking_matches_full_sort_across_rows_and_ties() {
    let mut order: Vec<_> = (0..256).collect();
    for top in [1, 8, 14, 255, 256] {
        for row in 0..8 {
            let logits: Vec<_> = (0..256)
                .map(|i| ((i * row * 17) % 37) as f32 - 3.)
                .collect();
            let mut expected = order.clone();
            expected.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]).then(i.cmp(&j)));
            assert_eq!(top_experts(&logits, &mut order, top), &expected[..top]);
        }
    }
}

/// [`moe`] over a routing from [`route`].
pub fn moe_routed(
    bank: &ExpertBank,
    x: &[f32],
    rows: usize,
    groups: &[Vec<(usize, f32)>],
    linears: impl Fn(&mut [LinearJob<'_>]) -> Result<(), Error>,
) -> Result<Vec<f32>, Error> {
    let d = bank.hidden();
    assert_eq!(x.len(), rows * d, "moe input");
    let active: Vec<(usize, &[(usize, f32)])> = groups
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(e, m)| (e, m.as_slice()))
        .collect();
    let inputs: Vec<Vec<f32>> = active
        .iter()
        .map(|(_, members)| {
            let mut xe = Vec::with_capacity(members.len() * d);
            for &(r, _) in *members {
                xe.extend_from_slice(&x[r * d..(r + 1) * d]);
            }
            xe
        })
        .collect();
    let shape = |w: &[Linear], (e, m): &(usize, &[(usize, f32)])| vec![0f32; m.len() * w[*e].rows];
    let mut gates: Vec<Vec<f32>> = active.iter().map(|a| shape(&bank.gate, a)).collect();
    let mut mids: Vec<Vec<f32>> = active.iter().map(|a| shape(&bank.up, a)).collect();
    let mut jobs = Vec::with_capacity(2 * active.len());
    for (((e, m), xe), (g, u)) in active
        .iter()
        .zip(&inputs)
        .zip(gates.iter_mut().zip(mids.iter_mut()))
    {
        jobs.push(LinearJob {
            w: &bank.gate[*e],
            x: xe,
            rows: m.len(),
            y: g,
        });
        jobs.push(LinearJob {
            w: &bank.up[*e],
            x: xe,
            rows: m.len(),
            y: u,
        });
    }
    linears(&mut jobs)?;
    drop(jobs);
    for (mid, gate) in mids.iter_mut().zip(&gates) {
        mul_act(mid, gate, Act::Silu);
    }
    let mut outs: Vec<Vec<f32>> = active
        .iter()
        .map(|(_, m)| vec![0f32; m.len() * d])
        .collect();
    let mut jobs: Vec<LinearJob<'_>> = active
        .iter()
        .zip(&mids)
        .zip(outs.iter_mut())
        .map(|(((e, m), mid), y)| LinearJob {
            w: &bank.down[*e],
            x: mid,
            rows: m.len(),
            y,
        })
        .collect();
    linears(&mut jobs)?;
    drop(jobs);
    let mut acc = vec![0f32; rows * d];
    for ((_, members), ye) in active.iter().zip(&outs) {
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

#[cfg(test)]
mod gdn_tests {
    use super::*;

    #[test]
    fn fused_row_matches_repeated_decay_update_and_dot() {
        let values = |seed: usize| {
            std::array::from_fn::<f32, 128, _>(|i| ((i * seed) % 139) as f32 / 301. - 0.21)
        };
        let mut expected = values(31);
        let mut actual = expected;
        for t in 1..=32 {
            let key = values(7 * t);
            let query = values(13 * t);
            let v = t as f32 / 53.;
            for x in &mut expected {
                *x *= 0.98;
            }
            let delta = (v - dot(&expected, &key)) * 0.35;
            for (x, k) in expected.iter_mut().zip(key) {
                *x += delta * k;
            }
            let y = gdn_row(&mut actual, &key, &query, v, 0.98, 0.35);
            assert_eq!(actual, expected);
            assert_eq!(y, dot(&expected, &query));
        }
    }

    #[test]
    fn value_head_order_survives_recurrent_updates() {
        for (cyclic_heads, expected) in [
            (true, [1., 2., 1., 2., 1., 2., 1., 2.]),
            (false, [1., 1., 2., 2., 1., 1., 2., 2.]),
        ] {
            let mut out = [0.; 8];
            gdn(Gdn {
                state: &mut [0.; 4],
                q: &[1., 2., 1., 2.],
                k: &[1.; 4],
                v: &[1.; 8],
                decay: &[1.; 8],
                beta: &[1., 1., 1., 1., 0., 0., 0., 0.],
                out: &mut out,
                tokens: 2,
                k_heads: 2,
                cyclic_heads,
                v_heads: 4,
                k_dim: 1,
                v_dim: 1,
            });
            assert_eq!(out, expected);
        }
    }
}
