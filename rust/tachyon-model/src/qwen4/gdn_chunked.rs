//! Chunked gated-delta (GDN) prefill kernel, opt-in and standalone.
//!
//! Port of the non-NAX `gated_delta_fused_chunk` kernel of MLX PR #4020
//! (merge commit 8f76a0aa, MIT) as an `mx.fast.metal_kernel` body, see
//! `gdn_chunked.metal`. Chunk size is fixed at C = 8 by the 8x8
//! `simdgroup_matrix` tile: the whole chunk's `(I + N)^-1`, `K K^T`, `Q K^T`
//! are single 8x8 tiles. Each simdgroup owns 8 value columns of one head and
//! keeps the `8 x Dk` state slice in registers. Nothing in production calls
//! this module; the recurrent kernels in `gdn.rs` stay the default.
//!
//! This file also carries the harness helpers (synthetic data in the model's
//! statistics, an f64 sequential reference, wrappers around the recurrent
//! kernels of `gdn.rs`) used by `qwen4_gdn_chunked` and the unit tests.

use std::sync::Mutex;

use tachyon_core::{DType, Error};
use tachyon_mlx::{MathMode, MetalKernel, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

use super::gdn::GdnKernel;

type R<T> = Result<T, Error>;

const SOURCE_FILE: &str = include_str!("gdn_chunked.metal");
const BODY_MARK: &str = "//// BODY\n";
const BODY_DVT_MARK: &str = "//// BODY_DVT\n";

/// Chunk length of the simdgroup kernel (the 8x8 tile edge).
pub const CHUNK: usize = 8;

/// Below this many tokens a launch is decode-like and the recurrent kernel wins.
pub const MIN_T: usize = 16;

/// Opt-in switch for an end-to-end hook: `TACHYON_GDN_CHUNK=1`.
pub fn enabled() -> bool {
    std::env::var("TACHYON_GDN_CHUNK").is_ok_and(|v| v == "1")
}

pub struct ChunkedGdn {
    kernel: MetalKernel,
    /// Simdgroups per threadgroup (value-column tiles of 8 per threadgroup).
    nsg: usize,
    /// Value tiles of 8 columns per simdgroup (1 = the upstream kernel text).
    dvt: usize,
}

impl ChunkedGdn {
    pub fn new() -> R<Self> {
        Self::with_simdgroups(2)
    }

    /// `nsg` simdgroups per threadgroup; must divide `Dv / 8`.
    pub fn with_simdgroups(nsg: usize) -> R<Self> {
        Self::with_config(nsg, 1)
    }

    /// `dvt` value tiles per simdgroup: 1 is the upstream kernel; 2/4 share
    /// the K-side work of a chunk across tiles (tachyon extension).
    pub fn with_config(nsg: usize, dvt: usize) -> R<Self> {
        let (header, rest) = SOURCE_FILE
            .split_once(BODY_MARK)
            .expect("gdn_chunked.metal body marker");
        let (body_up, body_dvt) = rest
            .split_once(BODY_DVT_MARK)
            .expect("gdn_chunked.metal dvt body marker");
        let body = if dvt == 1 { body_up } else { body_dvt };
        let options = MetalKernelOptions {
            header: header.to_owned(),
            math_mode: MathMode::Fast,
            ..MetalKernelOptions::default()
        };
        let kernel = tachyon_mlx::metal_kernel(
            "gated_delta_chunked_sg8",
            &["q", "k", "v", "g", "beta", "state_in", "T"],
            &["y", "state_out"],
            body,
            &options,
        )?;
        Ok(Self { kernel, nsg, dvt })
    }

    /// Same contract as `GdnKernel::forward`: `q/k: [B,T,Hk,Dk]`,
    /// `v: [B,T,Hv,Dv]`, `g/beta: [B,T,Hv]`, `state: [B,Hv,Dv,Dk]` f32.
    /// Returns `y: [B,T,Hv,Dv]` (dtype of `q`) and the new f32 state.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        g: &MlxArray,
        beta: &MlxArray,
        state: &MlxArray,
        b: usize,
        s: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
    ) -> R<(MlxArray, MlxArray)> {
        if dk % 8 != 0 || dv % 8 != 0 || hk == 0 || hv % hk != 0 || (dv / 8) % (self.nsg * self.dvt) != 0 {
            return Err(Error::InvalidConfig(format!(
                "gdn_chunked: unsupported shape dk={dk} dv={dv} hk={hk} hv={hv} nsg={}",
                self.nsg
            )));
        }
        let t = MlxArray::from_bytes(&[], DType::I32, &(s as i32).to_le_bytes())?;
        let dtype = dtype_of_name(&q.dtype())?;
        let outputs = [
            MetalOutput {
                shape: vec![b, s, hv, dv],
                dtype,
            },
            MetalOutput {
                shape: vec![b, hv, dv, dk],
                dtype: DType::F32,
            },
        ];
        let template = [
            ("InT", TemplateArg::DType(dtype)),
            ("Dk", TemplateArg::Int(dk as i32)),
            ("Dv", TemplateArg::Int(dv as i32)),
            ("Hk", TemplateArg::Int(hk as i32)),
            ("Hv", TemplateArg::Int(hv as i32)),
            ("C", TemplateArg::Int(CHUNK as i32)),
            ("NSG", TemplateArg::Int(self.nsg as i32)),
            ("DVT", TemplateArg::Int(self.dvt as i32)),
        ];
        let out = self.kernel.apply(
            &[q, k, v, g, beta, state, &t],
            &outputs,
            [32, (dv / 8 / self.dvt) as i32, (b * hv) as i32],
            [32, self.nsg as i32, 1],
            &template,
            None,
            false,
        )?;
        Ok((out[0].try_clone()?, out[1].try_clone()?))
    }
}

fn dtype_of_name(name: &str) -> R<DType> {
    match name {
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        "float32" => Ok(DType::F32),
        other => Err(Error::InvalidConfig(format!(
            "unsupported kernel dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Harness support: the recurrent kernels of gdn.rs behind one name.
// ---------------------------------------------------------------------------

/// Which recurrent kernel of `gdn.rs` a [`Recurrent`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recurrent {
    Generic,
    Packed,
    Pipelined,
}

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Build the production `GdnKernel` for one variant. `GdnKernel::new` reads
/// `TACHYON_GDN_PACKED` / `TACHYON_GDN_PIPE`, so the variant is selected by
/// setting them for the duration of the build (serialized by a lock; call
/// before other threads read these variables, e.g. from a bench `main`).
pub fn recurrent_kernel(which: Recurrent) -> R<RecurrentGdn> {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (packed, pipe) = match which {
        Recurrent::Generic => ("0", "0"),
        Recurrent::Packed => ("1", "0"),
        Recurrent::Pipelined => ("1", "1"),
    };
    let old = (
        std::env::var("TACHYON_GDN_PACKED").ok(),
        std::env::var("TACHYON_GDN_PIPE").ok(),
    );
    // SAFETY: serialized by ENV_LOCK; callers build kernels before spawning
    // threads that read these variables.
    unsafe {
        std::env::set_var("TACHYON_GDN_PACKED", packed);
        std::env::set_var("TACHYON_GDN_PIPE", pipe);
    }
    let kernel = GdnKernel::new();
    unsafe {
        match &old.0 {
            Some(v) => std::env::set_var("TACHYON_GDN_PACKED", v),
            None => std::env::remove_var("TACHYON_GDN_PACKED"),
        }
        match &old.1 {
            Some(v) => std::env::set_var("TACHYON_GDN_PIPE", v),
            None => std::env::remove_var("TACHYON_GDN_PIPE"),
        }
    }
    kernel.map(RecurrentGdn)
}

/// Public handle on a production recurrent kernel for the bench bin.
pub struct RecurrentGdn(GdnKernel);

impl RecurrentGdn {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        g: &MlxArray,
        beta: &MlxArray,
        state: &MlxArray,
        b: usize,
        s: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
    ) -> R<(MlxArray, MlxArray)> {
        self.0.forward(q, k, v, g, beta, state, b, s, hk, hv, dk, dv)
    }
}

// ---------------------------------------------------------------------------
// Harness support: synthetic data in the model's statistics.
// ---------------------------------------------------------------------------

fn lcg(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

/// Per-vector RMS normalization over the last axis (identity weight) times
/// `out_scale`, the model's `normalize_qk`.
fn rms_scale(x: &mut [f32], d: usize, out_scale: f32) {
    for row in x.chunks_mut(d) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = out_scale / (ms + 1e-6).sqrt();
        row.iter_mut().for_each(|v| *v *= inv);
    }
}

fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Inputs as the host sees them (bf16-rounded where the model feeds bf16) and
/// as MLX arrays in either bf16 (production) or f32 (numerics) dtype.
pub struct Dataset {
    pub b: usize,
    pub t: usize,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    pub state: Vec<f32>,
}

pub struct Inputs {
    pub q: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    pub g: MlxArray,
    pub beta: MlxArray,
    pub state: MlxArray,
}

impl Dataset {
    /// Model-like statistics: `||k||^2 ~ 1`, `||q||^2 ~ 1/Dk` (RMS-normalized,
    /// scaled `Dk^-0.5` / `Dk^-1`), optional key correlation `corr`
    /// (`k <- normalize(x + corr * u)`, one shared direction per head), gate
    /// `g = exp(-decay * u)` with `u ~ U[0,1)` (f32, underflows to 0 for strong
    /// decay as in the model), `beta = sigmoid(2 x)`, random f32 state.
    #[allow(clippy::too_many_arguments)]
    pub fn new(t: usize, hk: usize, hv: usize, decay: f32, corr: f32, seed: u32) -> Self {
        let (b, dk, dv) = (1usize, 128usize, 128usize);
        let inv = (dk as f32).powf(-0.5);
        let mut q = lcg(b * t * hk * dk, seed + 1);
        rms_scale(&mut q, dk, inv * inv);
        let mut k = lcg(b * t * hk * dk, seed + 2);
        if corr != 0.0 {
            let u = lcg(hk * dk, seed + 9);
            for (i, x) in k.iter_mut().enumerate() {
                *x += corr * u[i % (hk * dk)];
            }
        }
        rms_scale(&mut k, dk, inv);
        let v = lcg(b * t * hv * dv, seed + 3);
        let g: Vec<f32> = lcg(b * t * hv, seed + 4)
            .iter()
            .map(|x| (-decay * (x + 0.5)).exp())
            .collect();
        let beta: Vec<f32> = lcg(b * t * hv, seed + 5)
            .iter()
            .map(|x| 1.0 / (1.0 + (-2.0 * x).exp()))
            .collect();
        let state = lcg(b * hv * dv * dk, seed + 6);
        let bf = |mut x: Vec<f32>| {
            x.iter_mut().for_each(|v| *v = round_bf16(*v));
            x
        };
        Self {
            b,
            t,
            hk,
            hv,
            dk,
            dv,
            q: bf(q),
            k: bf(k),
            v: bf(v),
            g,
            beta: bf(beta),
            state,
        }
    }

    /// `bf16 = true`: q/k/v/beta bf16 like production; `false`: all f32.
    pub fn arrays(&self, bf16: bool) -> R<Inputs> {
        let (b, t, hk, hv, dk, dv) = (self.b, self.t, self.hk, self.hv, self.dk, self.dv);
        let dt = if bf16 { DType::BF16 } else { DType::F32 };
        Ok(Inputs {
            q: MlxArray::from_f32(&[b, t, hk, dk], &self.q)?.astype(dt)?,
            k: MlxArray::from_f32(&[b, t, hk, dk], &self.k)?.astype(dt)?,
            v: MlxArray::from_f32(&[b, t, hv, dv], &self.v)?.astype(dt)?,
            g: MlxArray::from_f32(&[b, t, hv], &self.g)?,
            beta: MlxArray::from_f32(&[b, t, hv], &self.beta)?.astype(dt)?,
            state: MlxArray::from_f32(&[b, hv, dv, dk], &self.state)?,
        })
    }

    /// Sequential recurrence in f64 on the host (the oracle); `y` is
    /// `[T, Hv, Dv]` and the final state `[Hv, Dv, Dk]`.
    pub fn reference_f64(&self) -> (Vec<f64>, Vec<f64>) {
        let (t, hk, hv, dk, dv) = (self.t, self.hk, self.hv, self.dk, self.dv);
        let mut y = vec![0.0f64; t * hv * dv];
        let mut st: Vec<f64> = self.state.iter().map(|&x| x as f64).collect();
        let per_head: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..hv)
                .map(|h| {
                    let hk_i = h / (hv / hk);
                    let s0: Vec<f64> = self.state[h * dv * dk..(h + 1) * dv * dk]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    scope.spawn(move || {
                        let mut s = s0;
                        let mut ys = vec![0.0f64; t * dv];
                        for ti in 0..t {
                            let kk: Vec<f64> = self.k[(ti * hk + hk_i) * dk..][..dk]
                                .iter()
                                .map(|&x| x as f64)
                                .collect();
                            let qq: Vec<f64> = self.q[(ti * hk + hk_i) * dk..][..dk]
                                .iter()
                                .map(|&x| x as f64)
                                .collect();
                            let gt = self.g[ti * hv + h] as f64;
                            let bt = self.beta[ti * hv + h] as f64;
                            for r in 0..dv {
                                let row = &mut s[r * dk..(r + 1) * dk];
                                let mut kv = 0.0;
                                for c in 0..dk {
                                    row[c] *= gt;
                                    kv += row[c] * kk[c];
                                }
                                let delta = (self.v[(ti * hv + h) * dv + r] as f64 - kv) * bt;
                                let mut out = 0.0;
                                for c in 0..dk {
                                    row[c] += kk[c] * delta;
                                    out += row[c] * qq[c];
                                }
                                ys[ti * dv + r] = out;
                            }
                        }
                        (ys, s)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (h, (ys, s)) in per_head.into_iter().enumerate() {
            for ti in 0..t {
                y[(ti * hv + h) * dv..][..dv].copy_from_slice(&ys[ti * dv..][..dv]);
            }
            st[h * dv * dk..(h + 1) * dv * dk].copy_from_slice(&s);
        }
        (y, st)
    }
}

/// Max abs difference of two host vectors.
pub fn max_abs(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - y).abs())
        .fold(0.0, f64::max)
}

pub fn max_abs_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .fold(0.0, f64::max)
}

/// Number of positions where two (bf16-valued) f32 vectors differ.
pub fn count_flips(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

pub fn host(a: &MlxArray) -> R<Vec<f32>> {
    a.astype(DType::F32)?.to_vec_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunked(
        kern: &ChunkedGdn,
        d: &Dataset,
        bf16: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let x = d.arrays(bf16).unwrap();
        let (y, s) = kern
            .forward(&x.q, &x.k, &x.v, &x.g, &x.beta, &x.state, 1, d.t, d.hk, d.hv, d.dk, d.dv)
            .unwrap();
        (host(&y).unwrap(), host(&s).unwrap())
    }

    fn run_packed(d: &Dataset, bf16: bool) -> (Vec<f32>, Vec<f32>) {
        let kern = GdnKernel::new().unwrap();
        let x = d.arrays(bf16).unwrap();
        let (y, s) = kern
            .forward(&x.q, &x.k, &x.v, &x.g, &x.beta, &x.state, 1, d.t, d.hk, d.hv, d.dk, d.dv)
            .unwrap();
        (host(&y).unwrap(), host(&s).unwrap())
    }

    /// f32 inputs, small head count so the f64 oracle is cheap: the chunked
    /// kernel must track the sequential recurrence to fp32 rounding, including
    /// a ragged tail (T % 8 != 0) and a T below one chunk.
    #[test]
    fn chunked_matches_f64_reference() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let kern = ChunkedGdn::new().unwrap();
        for (t, decay, corr) in [(5usize, 0.05f32, 0.0f32), (64, 0.05, 0.0), (77, 0.5, 0.0), (130, 0.05, 16.0), (64, 3.0, 0.0)] {
            let d = Dataset::new(t, 2, 4, decay, corr, 11 + t as u32);
            let (yr, sr) = d.reference_f64();
            let (yc, sc) = run_chunked(&kern, &d, false);
            let (yp, sp) = run_packed(&d, false);
            let (cy, cs) = (max_abs(&yc, &yr), max_abs(&sc, &sr));
            let (py, ps) = (max_abs(&yp, &yr), max_abs(&sp, &sr));
            eprintln!(
                "T={t} decay={decay} corr={corr}: chunked y {cy:.2e} state {cs:.2e} | packed y {py:.2e} state {ps:.2e}"
            );
            assert!(cy < 1e-4 && cs < 1e-4, "T={t} chunked y {cy} state {cs}");
            assert!(py < 1e-4 && ps < 1e-4);
        }
    }

    /// bf16 production dtypes at the real head counts against the packed
    /// kernel: y within a few bf16 ulps, state within fp32 noise.
    #[test]
    fn chunked_vs_packed_bf16() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let kern = ChunkedGdn::new().unwrap();
        for t in [16usize, 64, 100, 256] {
            let d = Dataset::new(t, 16, 32, 0.05, 0.0, 300 + t as u32);
            let (yc, sc) = run_chunked(&kern, &d, true);
            let (yp, sp) = run_packed(&d, true);
            let (ay, as_) = (max_abs_f32(&yc, &yp), max_abs_f32(&sc, &sp));
            let flips = count_flips(&yc, &yp);
            eprintln!("T={t}: chunked vs packed y {ay:.2e} state {as_:.2e}, bf16 flips {flips}/{}", yc.len());
            assert!(ay < 2e-2 && as_ < 1e-3, "T={t} y {ay} state {as_}");
        }
    }

    /// Sharing the K-side work across value tiles must not change the bits.
    #[test]
    fn dvt_variants_bit_identical() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let d = Dataset::new(45, 2, 4, 0.05, 0.0, 9);
        let base = run_chunked(&ChunkedGdn::with_config(2, 1).unwrap(), &d, true);
        for (nsg, dvt) in [(2usize, 2usize), (1, 4), (2, 4), (1, 8)] {
            let o = run_chunked(&ChunkedGdn::with_config(nsg, dvt).unwrap(), &d, true);
            let (fy, fs) = (count_flips(&base.0, &o.0), count_flips(&base.1, &o.1));
            eprintln!("nsg={nsg} dvt={dvt}: flips y {fy} state {fs}");
            assert!(fy == 0 && fs == 0, "nsg {nsg} dvt {dvt}");
        }
    }

    /// The threadgroup shape must not change the bits.
    #[test]
    fn simdgroups_per_threadgroup_bit_identical() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let d = Dataset::new(40, 2, 4, 0.05, 0.0, 5);
        let base = run_chunked(&ChunkedGdn::with_simdgroups(4).unwrap(), &d, true);
        for nsg in [1usize, 2, 8] {
            let o = run_chunked(&ChunkedGdn::with_simdgroups(nsg).unwrap(), &d, true);
            assert!(count_flips(&base.0, &o.0) == 0 && count_flips(&base.1, &o.1) == 0, "nsg {nsg}");
        }
    }
}
