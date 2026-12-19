//! The kernel seam. The model forward in [`crate::model`] runs on host f32
//! activations and calls a [`Kernels`] implementation for the three operations
//! that dominate its time. Every method has a reference body in
//! [`crate::reference`]; an accelerated kernel set overrides any subset and
//! must match the reference within the tolerances in `docs/BACKENDS.md`.
//!
//! Shapes are row-major and written as `[a, b]`; "row" means one token.

use tachyon_core::Error;

use crate::reference;
use crate::weights::{Bytes, Floats};

/// Affine-quantized weights as the checkpoint stores them: `w = q * scale +
/// bias` per `group` consecutive inputs. Value `j` of an output row sits at
/// bits `[bits * j, bits * (j + 1))` of the row's little-endian bit stream.
#[derive(Clone)]
pub struct QuantWeights {
    pub bits: u32,
    pub group: usize,
    /// `[rows, cols * bits / 8]` bytes.
    pub packed: Bytes,
    /// `[rows, cols / group]`.
    pub scales: Floats,
    /// `[rows, cols / group]`.
    pub biases: Floats,
}

#[derive(Clone)]
pub enum Weights {
    Quantized(QuantWeights),
    /// `[rows, cols]`.
    Dense(Floats),
}

/// A linear layer `y = x W^T` with `W: [rows, cols]`, borrowed from the
/// checkpoint mapping.
#[derive(Clone)]
pub struct Linear {
    /// Dense id in `0..n` over the weights handed to a device or kernel set,
    /// in load order, stable for the model's lifetime: an accelerator keys
    /// its device copy of the weights on it. Weights read only on the host
    /// (the token embedding, the n-gram tables) carry `usize::MAX`.
    pub id: usize,
    pub rows: usize,
    pub cols: usize,
    pub weights: Weights,
}

impl Linear {
    /// The mapped byte ranges a product with this layer reads.
    pub fn ranges(&self) -> Vec<Bytes> {
        match &self.weights {
            Weights::Quantized(q) => vec![
                q.packed.clone(),
                q.scales.bytes.clone(),
                q.biases.bytes.clone(),
            ],
            Weights::Dense(f) => vec![f.bytes.clone()],
        }
    }

    /// The same layer with its weights copied into process memory
    /// ([`Bytes::resident`]).
    pub fn resident(&self) -> std::io::Result<Linear> {
        let weights = match &self.weights {
            Weights::Quantized(q) => Weights::Quantized(QuantWeights {
                bits: q.bits,
                group: q.group,
                packed: q.packed.resident()?,
                scales: q.scales.resident()?,
                biases: q.biases.resident()?,
            }),
            Weights::Dense(f) => Weights::Dense(f.resident()?),
        };
        Ok(Linear {
            weights,
            ..self.clone()
        })
    }
}

/// One linear of a batch handed to [`Kernels::linears`]: `y = x W^T` with
/// `x: [rows, w.cols]`, `y: [rows, w.rows]`.
pub struct LinearJob<'a> {
    pub w: &'a Linear,
    pub x: &'a [f32],
    pub rows: usize,
    pub y: &'a mut [f32],
}

/// Causal scaled dot-product attention with grouped KV heads.
pub struct Attention<'a> {
    /// `[rows, heads, head_dim]`, RoPE applied.
    pub q: &'a [f32],
    /// `[len, kv_heads, head_dim]`: the whole cache, `len >= offset + rows`.
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Absolute position of row 0; row `r` attends to positions `0..=offset + r`.
    pub offset: usize,
    pub scale: f32,
    /// Sliding window: row `r` attends only to the last `window` positions up
    /// to and including its own. 0 attends to all of them.
    pub window: usize,
}

/// The gated delta rule over `tokens` steps. Per value head `h` with key head
/// `h / (v_heads / k_heads)`, the state `S: [v_dim, k_dim]` evolves as
/// `S <- decay * S`, `S <- S + beta * (v - S k) k^T`, and emits `y = S q`.
pub struct Gdn<'a> {
    /// `[v_heads, v_dim, k_dim]`, updated in place.
    pub state: &'a mut [f32],
    /// `[tokens, k_heads, k_dim]`, already normalized and scaled.
    pub q: &'a [f32],
    pub k: &'a [f32],
    /// `[tokens, v_heads, v_dim]`.
    pub v: &'a [f32],
    /// `[tokens, v_heads]`.
    pub decay: &'a [f32],
    pub beta: &'a [f32],
    /// `[tokens, v_heads, v_dim]`.
    pub out: &'a mut [f32],
    pub tokens: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
}

pub trait Kernels: Send + Sync {
    /// The kernel set's name, as `--backend` takes it.
    fn name(&self) -> &str;

    /// What it runs on, for logs and the MCP `runtime_stats` tool.
    fn device(&self) -> String {
        format!("host, {} threads", rayon::current_num_threads())
    }

    /// Called once per linear layer at load, before any other call: upload or
    /// repack the weights here.
    fn prepare(&mut self, _w: &Linear) -> Result<(), Error> {
        Ok(())
    }

    /// `y[r] = W x[r]` for `rows` rows: `x: [rows, w.cols]`, `y: [rows, w.rows]`.
    fn linear(&self, w: &Linear, x: &[f32], rows: usize, y: &mut [f32]) -> Result<(), Error> {
        reference::linear(w, x, rows, y);
        Ok(())
    }

    /// Independent linears, as a MoE step issues them (the gate and up of
    /// every chosen expert, then their downs): a kernel set may run them as
    /// one parallel region instead of one per linear.
    fn linears(&self, jobs: &mut [LinearJob<'_>]) -> Result<(), Error> {
        reference::linears(jobs);
        Ok(())
    }

    /// `out: [rows, heads, head_dim]`.
    fn attention(&self, a: &Attention<'_>, out: &mut [f32]) -> Result<(), Error> {
        reference::attention(a, out);
        Ok(())
    }

    fn gdn(&self, g: Gdn<'_>) -> Result<(), Error> {
        reference::gdn(g);
        Ok(())
    }
}

/// The reference kernels on the host CPU.
pub struct Cpu;

impl Kernels for Cpu {
    fn name(&self) -> &str {
        "cpu"
    }
}

/// Kernel sets compiled into this build.
pub fn available() -> Vec<&'static str> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut sets = vec!["cpu"];
    #[cfg(target_arch = "aarch64")]
    if crate::neon::supported() {
        sets.push("neon-i8");
    }
    sets
}

pub fn create(name: &str) -> Result<Box<dyn Kernels>, Error> {
    match name {
        "cpu" => Ok(Box::new(Cpu)),
        #[cfg(target_arch = "aarch64")]
        "neon-i8" => Ok(Box::new(crate::neon::NeonI8::new()?)),
        other => Err(Error::InvalidConfig(format!(
            "kernel set {other:?} is not in this build (built: {})",
            available().join(", ")
        ))),
    }
}
