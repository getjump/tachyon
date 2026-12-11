//! Reference kernels: plain Rust, f32 accumulation, threads via rayon. They
//! define the numerics every accelerated kernel set is compared against.

use rayon::prelude::*;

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
