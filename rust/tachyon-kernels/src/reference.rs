//! Device-free host references for every kernel.
//!
//! Each kernel has a scalar form that mirrors its MSL body element by element,
//! and a vector form that processes elements in chunks. The two agree by
//! construction on the per-element math, which makes the reference test a
//! self-check of the index arithmetic the GPU shares. `tests/parity.rs` is the
//! second half: it runs the compiled kernel when a Metal device exists.

/// SiLU / swish, exactly `x * sigmoid(x)` with fp32.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Scalar fused gate/up + SwiGLU.
///
/// `gate_up` is `[rows, 2 * hidden]` with the gate half first, matching a
/// gate/up weight concatenated on the output axis; output is `[rows, hidden]`.
pub fn swiglu_scalar(gate_up: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    assert_eq!(gate_up.len(), rows * 2 * hidden, "gate_up length");
    let mut out = vec![0.0f32; rows * hidden];
    for row in 0..rows {
        let base = row * 2 * hidden;
        for col in 0..hidden {
            out[row * hidden + col] = silu(gate_up[base + col]) * gate_up[base + hidden + col];
        }
    }
    out
}

/// Vector form: four output elements per step. Same per-element arithmetic as
/// [`swiglu_scalar`], so results agree bit for bit.
pub fn swiglu_vector(gate_up: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    assert_eq!(gate_up.len(), rows * 2 * hidden, "gate_up length");
    let total = rows * hidden;
    let mut out = vec![0.0f32; total];
    let mut done = 0usize;
    while done < total {
        let lanes = (total - done).min(4);
        let mut values = [0.0f32; 4];
        for (lane, value) in values.iter_mut().enumerate().take(lanes) {
            let index = done + lane;
            let row = index / hidden;
            let col = index - row * hidden;
            let base = row * 2 * hidden;
            let gate = gate_up[base + col];
            let up = gate_up[base + hidden + col];
            *value = (gate / (1.0 + (-gate).exp())) * up;
        }
        out[done..done + lanes].copy_from_slice(&values[..lanes]);
        done += lanes;
    }
    out
}

/// Scalar `y = x @ w^T`: `x` is `[rows, k]`, `w` is `[cols, k]`, `y` is
/// `[rows, cols]`. This is the contract of a quantized matmul with
/// `transpose = true` after dequantization.
pub fn qmm_scalar(x: &[f32], w: &[f32], rows: usize, cols: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * k, "x length");
    assert_eq!(w.len(), cols * k, "w length");
    let mut y = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x[r * k + i] * w[c * k + i];
            }
            y[r * cols + c] = acc;
        }
    }
    y
}

/// Vector form: four independent K accumulators per output, reduced at the end.
/// Same values as [`qmm_scalar`] up to fp32 summation order.
pub fn qmm_vector(x: &[f32], w: &[f32], rows: usize, cols: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * k, "x length");
    assert_eq!(w.len(), cols * k, "w length");
    let mut y = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut lanes = [0.0f32; 4];
            let mut i = 0usize;
            while i + 4 <= k {
                for (lane, acc) in lanes.iter_mut().enumerate() {
                    *acc += x[r * k + i + lane] * w[c * k + i + lane];
                }
                i += 4;
            }
            let mut acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            let mut tail = 0.0f32;
            while i < k {
                tail += x[r * k + i] * w[c * k + i];
                i += 1;
            }
            acc += tail;
            y[r * cols + c] = acc;
        }
    }
    y
}

/// Pack eight-bit codes the way MLX packs an affine 8-bit tensor: four codes
/// per little-endian `u32`, code `j` occupying bits `8 * j`.
pub fn pack_codes_8bit(codes: &[u8]) -> Vec<u32> {
    assert_eq!(codes.len() % 4, 0, "codes must fill u32 words");
    codes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Scalar MLX affine 8-bit dequant: `value = code * scale + bias`, one
/// `(scale, bias)` pair per `group` values along the last axis.
pub fn kv_dequant_8bit_scalar(
    packed: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    dim: usize,
    group: usize,
) -> Vec<f32> {
    assert_eq!(dim % 4, 0, "dim must fill u32 words");
    assert_eq!(dim % group, 0, "group must tile dim");
    let words = dim / 4;
    let groups = dim / group;
    assert_eq!(packed.len(), rows * words, "packed length");
    assert_eq!(scales.len(), rows * groups, "scales length");
    assert_eq!(biases.len(), rows * groups, "biases length");

    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        for col in 0..dim {
            let word = packed[row * words + col / 4];
            let code = (word >> (8 * (col % 4))) & 0xff;
            let group_index = col / group;
            let scale = scales[row * groups + group_index];
            let bias = biases[row * groups + group_index];
            out[row * dim + col] = code as f32 * scale + bias;
        }
    }
    out
}

/// Vector form: decodes all four codes of a word before storing, same
/// `code * scale + bias` arithmetic.
pub fn kv_dequant_8bit_vector(
    packed: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    dim: usize,
    group: usize,
) -> Vec<f32> {
    assert_eq!(dim % 4, 0, "dim must fill u32 words");
    assert_eq!(dim % group, 0, "group must tile dim");
    let words = dim / 4;
    let groups = dim / group;
    assert_eq!(packed.len(), rows * words, "packed length");
    assert_eq!(scales.len(), rows * groups, "scales length");
    assert_eq!(biases.len(), rows * groups, "biases length");

    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        for word_index in 0..words {
            let word = packed[row * words + word_index];
            let mut values = [0.0f32; 4];
            for (lane, value) in values.iter_mut().enumerate() {
                let col = word_index * 4 + lane;
                let code = (word >> (8 * lane)) & 0xff;
                let group_index = col / group;
                *value = code as f32 * scales[row * groups + group_index]
                    + biases[row * groups + group_index];
            }
            out[row * dim + word_index * 4..row * dim + word_index * 4 + 4]
                .copy_from_slice(&values);
        }
    }
    out
}
