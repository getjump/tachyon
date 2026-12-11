//! Fused gated-delta recurrence, ported from `mlx_lm.kernels.gated_delta`
//! (mlx-lm, MIT License, Copyright (c) 2023 Apple Inc.; `third_party/LICENSE.mlx-lm`).
//!
//! The eager path in `layers::gated_delta_ops` replays the kernel's fma and
//! reduction tree one token at a time; this launches the same packed Metal
//! kernel for the full prefill / one decode step. Eligible shapes only:
//! Dk=128, Dv=128, scalar gates, f32 state. Other shapes keep the eager path.

use std::cell::OnceCell;

use tachyon_core::{DType, Error};
use tachyon_mlx::{MathMode, MetalKernel, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

const SOURCE: &str = r#"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * static_cast<float>(g_[hv_idx]);
            kv_mem = fma(state[i], static_cast<float>(k_[s_idx]), kv_mem);
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) *
                       static_cast<float>(beta_[hv_idx]);

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = fma(static_cast<float>(k_[s_idx]), delta, state[i]);
            out = fma(state[i], static_cast<float>(q_[s_idx]), out);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
"#;

/// Software-pipelined prefill kernel (8 lanes per value row, 12-token blocks),
/// generated from oMLX's `gated_delta_pipelined` (Apache-2.0,
/// `omlx/custom_kernels/attention/gated_delta.py`). Same recurrence, different
/// fp32 summation order of the two 128-wide dots, so not bit-identical to
/// [`SOURCE`]; opt-in via `TACHYON_GDN_PIPE=1`.
const PIPE_SOURCE: &str = include_str!("gdn_pipelined.metal");
const PIPE_HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\n";
const PIPE_DB: usize = 16;
/// Below this many tokens the launch is decode-like; keep the generic kernel.
const PIPE_MIN_T: usize = 16;

/// Packed kernel (4 lanes per value row), see `gdn_packed.metal`. Bit-exactness
/// vs [`SOURCE`] is checked by `packed_vs_generic_bit_exact`.
const PACKED_SOURCE: &str = include_str!("gdn_packed.metal");
const PACKED_ROWS: usize = 8;

/// The packed kernel is bit-exact with the generic one and on by default;
/// `TACHYON_GDN_PACKED=0` falls back to the generic kernel.
fn use_packed() -> bool {
    !std::env::var("TACHYON_GDN_PACKED").is_ok_and(|v| v == "0")
}

fn use_pipe() -> bool {
    std::env::var("TACHYON_GDN_PIPE").is_ok_and(|v| v == "1")
}

/// The Metal kernel on Metal; elsewhere (CUDA, CPU) MLX's own
/// `fast::gated_delta_update`, which has a CUDA kernel. `TACHYON_GDN_CORE=1`
/// selects the MLX op on Metal too, for A/B and parity.
pub(crate) struct GdnKernel {
    kernel: Option<MetalKernel>,
    pipe: Option<MetalKernel>,
    packed: Option<MetalKernel>,
}

fn use_core_op() -> bool {
    !tachyon_mlx::metal_available() || std::env::var("TACHYON_GDN_CORE").is_ok_and(|v| v == "1")
}

/// Whether the recurrence runs the Metal kernels (generic or packed, one set
/// of bits) rather than MLX's `fast::gated_delta_update`.
pub(crate) fn metal_recurrence() -> bool {
    !use_core_op()
}

impl GdnKernel {
    pub fn new() -> Result<Self, Error> {
        Self::build_with(use_pipe(), use_packed())
    }

    fn build(pipelined: bool) -> Result<Self, Error> {
        Self::build_with(pipelined, false)
    }

    fn build_with(pipelined: bool, packed: bool) -> Result<Self, Error> {
        let kernel = if use_core_op() {
            None
        } else {
            let options = MetalKernelOptions {
                math_mode: MathMode::Fast,
                ..MetalKernelOptions::default()
            };
            Some(tachyon_mlx::metal_kernel(
                "gated_delta_generic",
                &["q", "k", "v", "g", "beta", "state_in", "T"],
                &["y", "state_out"],
                SOURCE,
                &options,
            )?)
        };
        let pipe = if kernel.is_some() && pipelined {
            let options = MetalKernelOptions {
                header: PIPE_HEADER.to_owned(),
                math_mode: MathMode::Fast,
                ..MetalKernelOptions::default()
            };
            Some(tachyon_mlx::metal_kernel(
                "gated_delta_pipelined",
                &["q", "k", "v", "g", "beta", "state_in", "T"],
                &["y", "state_out"],
                PIPE_SOURCE,
                &options,
            )?)
        } else {
            None
        };
        let packed = if kernel.is_some() && packed {
            let options = MetalKernelOptions {
                math_mode: MathMode::Safe,
                ..MetalKernelOptions::default()
            };
            Some(tachyon_mlx::metal_kernel(
                "gated_delta_packed",
                &["q", "k", "v", "g", "beta", "state_in", "T"],
                &["y", "state_out"],
                PACKED_SOURCE,
                &options,
            )?)
        } else {
            None
        };
        let this = Self { kernel, pipe, packed };
        this.warm()?;
        Ok(this)
    }

    /// Force the one-time Metal JIT now, with dummy shapes, so the first real
    /// request does not pay it.
    fn warm(&self) -> Result<(), Error> {
        let (b, s, hk, hv, dk, dv) = (1, 1, 16, 32, 128, 128);
        let q = MlxArray::zeros(&[b, s, hk, dk], DType::BF16)?;
        let k = MlxArray::zeros(&[b, s, hk, dk], DType::BF16)?;
        let v = MlxArray::zeros(&[b, s, hv, dv], DType::BF16)?;
        let g = MlxArray::zeros(&[b, s, hv], DType::F32)?;
        let beta = MlxArray::zeros(&[b, s, hv], DType::BF16)?;
        let state = MlxArray::zeros(&[b, hv, dv, dk], DType::F32)?;
        let (y, st) = self.forward(&q, &k, &v, &g, &beta, &state, b, s, hk, hv, dk, dv)?;
        tachyon_mlx::eval(&[y, st])?;
        if self.pipe.is_some() {
            let (b, s) = (1, PIPE_MIN_T);
            let q = MlxArray::zeros(&[b, s, hk, dk], DType::BF16)?;
            let k = MlxArray::zeros(&[b, s, hk, dk], DType::BF16)?;
            let v = MlxArray::zeros(&[b, s, hv, dv], DType::BF16)?;
            let g = MlxArray::zeros(&[b, s, hv], DType::F32)?;
            let beta = MlxArray::zeros(&[b, s, hv], DType::BF16)?;
            let state = MlxArray::zeros(&[b, hv, dv, dk], DType::F32)?;
            let (y, st) = self.forward(&q, &k, &v, &g, &beta, &state, b, s, hk, hv, dk, dv)?;
            tachyon_mlx::eval(&[y, st])?;
        }
        Ok(())
    }

    /// `q/k: [B,T,Hk,Dk]`, `v: [B,T,Hv,Dv]`, `g/beta: [B,T,Hv]`,
    /// `state: [B,Hv,Dv,Dk]` f32. Returns `y: [B,T,Hv,Dv]` and the new state.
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
    ) -> Result<(MlxArray, MlxArray), Error> {
        let Some(kernel) = &self.kernel else {
            return tachyon_mlx::gated_delta_update(q, k, v, g, beta, state);
        };
        let t = MlxArray::from_bytes(&[], DType::I32, &(s as i32).to_le_bytes())?;
        let dtype = dtype_of_name(&q.dtype())?;
        if let Some(pipe) = &self.pipe
            && s >= PIPE_MIN_T
            && dk == 128
            && dv % PIPE_DB == 0
            && hk > 0
            && hv % hk == 0
            && k.dtype() == q.dtype()
            && v.dtype() == q.dtype()
        {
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
            ];
            let out = pipe.apply(
                &[q, k, v, g, beta, state, &t],
                &outputs,
                [(8 * dv) as i32, hv as i32, b as i32],
                [(8 * PIPE_DB) as i32, 1, 1],
                &template,
                None,
                false,
            )?;
            return Ok((out[0].try_clone()?, out[1].try_clone()?));
        }
        if let Some(packed) = &self.packed
            && dk == 128
            && dv % PACKED_ROWS == 0
            && hk > 0
            && hv % hk == 0
            && g.dtype() == "float32"
            && state.dtype() == "float32"
        {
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
                ("StT", TemplateArg::DType(DType::F32)),
                ("Dk", TemplateArg::Int(dk as i32)),
                ("Dv", TemplateArg::Int(dv as i32)),
                ("Hk", TemplateArg::Int(hk as i32)),
                ("Hv", TemplateArg::Int(hv as i32)),
            ];
            let out = packed.apply(
                &[q, k, v, g, beta, state, &t],
                &outputs,
                [32, (dv / PACKED_ROWS) as i32, (b * hv) as i32],
                [32, 2, 1],
                &template,
                None,
                false,
            )?;
            return Ok((out[0].try_clone()?, out[1].try_clone()?));
        }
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
            ("StT", TemplateArg::DType(DType::F32)),
            ("Dk", TemplateArg::Int(dk as i32)),
            ("Dv", TemplateArg::Int(dv as i32)),
            ("Hk", TemplateArg::Int(hk as i32)),
            ("Hv", TemplateArg::Int(hv as i32)),
        ];
        let out = kernel.apply(
            &[q, k, v, g, beta, state, &t],
            &outputs,
            [32, dv as i32, (b * hv) as i32],
            [32, 16, 1],
            &template,
            None,
            false,
        )?;
        Ok((out[0].try_clone()?, out[1].try_clone()?))
    }
}

fn dtype_of_name(name: &str) -> Result<DType, Error> {
    match name {
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        "float32" => Ok(DType::F32),
        "int32" => Ok(DType::I32),
        "uint32" => Ok(DType::U32),
        other => Err(Error::InvalidConfig(format!(
            "unsupported kernel dtype {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::layers::gated_delta_ops;

    fn arr(shape: &[usize], seed: u32) -> MlxArray {
        let n: usize = shape.iter().product();
        let mut x = seed;
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect();
        MlxArray::from_f32(shape, &vals).unwrap()
    }

    fn bf16(a: MlxArray) -> MlxArray {
        a.astype(DType::BF16).unwrap()
    }

    /// Inputs with the real dtypes: q/k/v/beta bf16, g f32 in (0, 1), state f32.
    #[allow(clippy::type_complexity)]
    fn real_inputs(
        t: usize,
        seed: u32,
    ) -> (MlxArray, MlxArray, MlxArray, MlxArray, MlxArray, MlxArray) {
        let (b, hk, hv, dk, dv) = (1, 16, 32, 128, 128);
        let q = bf16(arr(&[b, t, hk, dk], seed + 1).multiply_scalar(0.25).unwrap());
        let k = bf16(arr(&[b, t, hk, dk], seed + 2).multiply_scalar(0.25).unwrap());
        let v = bf16(arr(&[b, t, hv, dv], seed + 3));
        let g = arr(&[b, t, hv], seed + 4)
            .multiply_scalar(2.0)
            .unwrap()
            .sigmoid()
            .unwrap();
        let beta = bf16(arr(&[b, t, hv], seed + 5).sigmoid().unwrap());
        let state = arr(&[b, hv, dv, dk], seed + 6);
        (q, k, v, g, beta, state)
    }

    fn diff(a: &MlxArray, b: &MlxArray) -> (f32, f32, bool) {
        let a = a.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        let b = b.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        let (mut abs, mut rel, mut exact) = (0.0f32, 0.0f32, true);
        for (x, y) in a.iter().zip(&b) {
            exact &= x.to_bits() == y.to_bits();
            let d = (x - y).abs();
            abs = abs.max(d);
            rel = rel.max(d / x.abs().max(1e-6));
        }
        (abs, rel, exact)
    }

    /// Old generic kernel vs the pipelined one on the real shapes and dtypes.
    /// Reports max abs/rel diff and whether y and state_out are bit-identical.
    #[test]
    fn pipelined_vs_generic_numerics() {
        let old = GdnKernel::build(false).unwrap();
        let new = GdnKernel::build(true).unwrap();
        let (hk, hv, dk, dv) = (16, 32, 128, 128);
        for t in [1usize, 2, 255, 256, 1024, 2048] {
            let (q, k, v, g, beta, state) = real_inputs(t, 100 + t as u32);
            let (y0, s0) = old
                .forward(&q, &k, &v, &g, &beta, &state, 1, t, hk, hv, dk, dv)
                .unwrap();
            let (y1, s1) = new
                .forward(&q, &k, &v, &g, &beta, &state, 1, t, hk, hv, dk, dv)
                .unwrap();
            let (ya, yr, ye) = diff(&y0, &y1);
            let (sa, sr, se) = diff(&s0, &s1);
            eprintln!(
                "T={t}: y abs {ya:e} rel {yr:e} exact {ye}; state abs {sa:e} rel {sr:e} exact {se}"
            );
            // Not bit-identical by construction (summation order). Bound it.
            assert!(sa < 1e-3 && ya < 1e-2, "T={t} y {ya} state {sa}");
        }
    }

    /// The mlx-lm packed layout with explicit fma against the generic kernel:
    /// y and state_out must be bit-identical.
    #[test]
    fn packed_vs_generic_bit_exact() {
        let old = GdnKernel::build_with(false, false).unwrap();
        let new = GdnKernel::build_with(false, true).unwrap();
        let (hk, hv, dk, dv) = (16, 32, 128, 128);
        for t in [1usize, 7, 64, 257, 2048] {
            let (q, k, v, g, beta, state) = real_inputs(t, 300 + t as u32);
            let (y0, s0) = old
                .forward(&q, &k, &v, &g, &beta, &state, 1, t, hk, hv, dk, dv)
                .unwrap();
            let (y1, s1) = new
                .forward(&q, &k, &v, &g, &beta, &state, 1, t, hk, hv, dk, dv)
                .unwrap();
            let (ya, yr, ye) = diff(&y0, &y1);
            let (sa, sr, se) = diff(&s0, &s1);
            eprintln!("PACKED T={t}: y abs {ya:e} rel {yr:e} exact {ye}; state abs {sa:e} rel {sr:e} exact {se}");
            assert!(ye && se, "packed not bit-exact at T={t}");
        }
    }

    /// Microbenchmark: `cargo test --release -p tachyon-model gdn_kernel_bench -- --ignored --nocapture`.
    /// Synthetic inputs only; does not read model weights.
    #[test]
    #[ignore]
    fn gdn_kernel_bench() {
        let generic = GdnKernel::build_with(false, false).unwrap();
        let packed = GdnKernel::build_with(false, true).unwrap();
        let pipe = GdnKernel::build_with(true, false).unwrap();
        let (hk, hv, dk, dv) = (16, 32, 128, 128);
        for t in [1usize, 256, 1024, 2048] {
            let (q, k, v, g, beta, state) = real_inputs(t, 7);
            let mut res = Vec::new();
            for kern in [&generic, &packed, &pipe] {
                let run = |n: usize| {
                    let t0 = std::time::Instant::now();
                    for _ in 0..n {
                        let (y, s) = kern
                            .forward(&q, &k, &v, &g, &beta, &state, 1, t, hk, hv, dk, dv)
                            .unwrap();
                        tachyon_mlx::eval(&[y, s]).unwrap();
                    }
                    t0.elapsed().as_secs_f64() * 1e3 / n as f64
                };
                run(3);
                let mut best = f64::MAX;
                for _ in 0..5 {
                    best = best.min(run(10));
                }
                res.push(best);
            }
            eprintln!(
                "BENCH T={t}: generic {:.3} ms, packed {:.3} ms ({:.2}x), pipelined {:.3} ms ({:.2}x)",
                res[0], res[1], res[0] / res[1], res[2], res[0] / res[2]
            );
        }
    }

    #[test]
    fn generic_kernel_matches_eager_recurrence() {
        let (b, t, hk, hv, dk, dv) = (1, 4, 16, 32, 128, 128);
        let q = arr(&[b, t, hk, dk], 1);
        let k = arr(&[b, t, hk, dk], 2);
        let v = arr(&[b, t, hv, dv], 3);
        let g = arr(&[b, t, hv], 4).multiply_scalar(0.01).unwrap();
        let beta = arr(&[b, t, hv], 5).sigmoid().unwrap();
        let state = arr(&[b, hv, dv, dk], 6);
        let kernel = GdnKernel::new().unwrap();
        let (y, s) = kernel
            .forward(&q, &k, &v, &g, &beta, &state, b, t, hk, hv, dk, dv)
            .unwrap();
        let (ye, se) = gated_delta_ops(&q, &k, &v, &g, &beta, b, t, hv, dk, dv, state).unwrap();
        let ydv = y
            .subtract(&ye)
            .unwrap()
            .abs()
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let sdv = s
            .subtract(&se)
            .unwrap()
            .abs()
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let yd = ydv.into_iter().fold(0.0f32, f32::max);
        let sd = sdv.into_iter().fold(0.0f32, f32::max);
        eprintln!("kernel vs eager: y max abs {yd:e}, state max abs {sd:e}");
        assert!(yd < 1e-5, "y max abs {yd}");
        assert!(sd < 1e-5, "state max abs {sd}");
    }

    /// The path CUDA and CPU take: MLX's `fast::gated_delta_update` must keep
    /// the eager recurrence's semantics (decay `g`, `beta`, state layout).
    #[test]
    fn core_op_matches_eager_recurrence() {
        let max_abs = |a: &MlxArray, b: &MlxArray| {
            a.subtract(b)
                .unwrap()
                .abs()
                .unwrap()
                .to_vec_f32()
                .unwrap()
                .into_iter()
                .fold(0.0f32, f32::max)
        };
        for (b, t) in [(1, 1), (1, 7), (2, 33)] {
            let (hk, hv, dk, dv) = (16, 32, 128, 128);
            let q = arr(&[b, t, hk, dk], 11);
            let k = arr(&[b, t, hk, dk], 12);
            let v = arr(&[b, t, hv, dv], 13);
            let g = arr(&[b, t, hv], 14).sigmoid().unwrap();
            let beta = arr(&[b, t, hv], 15).sigmoid().unwrap();
            let state = arr(&[b, hv, dv, dk], 16);
            let (y, s) = tachyon_mlx::gated_delta_update(&q, &k, &v, &g, &beta, &state).unwrap();
            let (ye, se) = gated_delta_ops(&q, &k, &v, &g, &beta, b, t, hv, dk, dv, state).unwrap();
            assert_eq!(y.shape(), ye.shape());
            assert_eq!(s.shape(), se.shape());
            let (yd, sd) = (max_abs(&y, &ye), max_abs(&s, &se));
            eprintln!("core op vs eager b={b} t={t}: y {yd:e}, state {sd:e}");
            assert!(yd < 1e-4, "y max abs {yd} at b={b} t={t}");
            assert!(sd < 1e-4, "state max abs {sd} at b={b} t={t}");
        }
    }
}

thread_local! {
    static SHARED: OnceCell<GdnKernel> = const { OnceCell::new() };
}

/// One kernel per thread, shared by all 40 GDN layers. Compiling per layer
/// repeats the same JIT work 30 times and inflates the first request's TTFT.
pub(crate) fn with_shared<T>(f: impl FnOnce(&GdnKernel) -> Result<T, Error>) -> Result<T, Error> {
    SHARED.with(|cell| {
        if cell.get().is_none() {
            let kernel = GdnKernel::new()?;
            let _ = cell.set(kernel);
        }
        f(cell.get().expect("gdn kernel initialized"))
    })
}
