//! Scalar reference dequantizers for the GGML K-quants Q4_K and Q6_K.
//!
//! These are deliberately simple, allocation-light ports of
//! `dequantize_row_q4_K` / `dequantize_row_q6_K` from `ggml-quants.c`
//! (ggml / llama.cpp, MIT License, Copyright (c) 2023-2026 The ggml authors;
//! `third_party/LICENSE.ggml`). They
//! exist as an oracle for the kernels: no SIMD, no MLX, no model code. Every
//! access is bounds-checked and every byte length is validated before a block
//! is decoded, so no input can panic.
//!
//! # Q4_K block layout (144 bytes, 256 elements)
//!
//! ```text
//! offset  size  field
//! 0       2     d      fp16 super-block scale for the 6-bit sub-block scales
//! 2       2     dmin   fp16 super-block scale for the 6-bit sub-block mins
//! 4       12    scales eight 6-bit scales `sc[0..8]` and eight 6-bit mins `m[0..8]`
//! 16      128   qs     4 groups x 32 bytes of nibble pairs
//! ```
//!
//! The 256 elements are 8 sub-blocks of 32. Sub-block `j` (0..=7) uses scales
//! `sc[j]` and `m[j]`; with `d1 = d * sc[j]` and `m1 = dmin * m[j]`:
//!
//! ```text
//! x = d1 * q - m1            q in 0..=15
//! ```
//!
//! `qs` is consumed in 32-byte groups; group `g` (0..=3) covers sub-blocks
//! `2g` and `2g+1`:
//!
//! ```text
//! element 64g + l        <- low  nibble of qs[32g + l]   (sub-block 2g)
//! element 64g + 32 + l   <- high nibble of qs[32g + l]   (sub-block 2g+1)
//! ```
//!
//! The 12 scale bytes pack the 8 six-bit scales and mins (see
//! [`q4_k_scale_min`]):
//!
//! ```text
//! j <  4: sc[j] = scales[j]     & 0x3f,  m[j] = scales[j + 4] & 0x3f
//! j >= 4: sc[j] = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4)
//!         m[j]  = (scales[j + 4] >> 4)   | ((scales[j]     >> 6) << 4)
//! ```
//!
//! # Q6_K block layout (210 bytes, 256 elements)
//!
//! ```text
//! offset  size  field
//! 0       128   ql     low 4 bits of each 6-bit quant
//! 128     64    qh     high 2 bits of each 6-bit quant
//! 192     16    scales int8 scales, one per 16 elements
//! 208     2     d      fp16 super-block scale
//! ```
//!
//! The block is two halves of 128 elements; within half `h` (0..=1) the
//! pointers advance by `ql += 64`, `qh += 32`, `scales += 8`. For lane
//! `l` (0..=31), with `is = l / 16`:
//!
//! ```text
//! q1 = (ql[l] & 0xf)      | ((qh[l] >> 0 & 3) << 4)   at 128h + l
//! q2 = (ql[l + 32] & 0xf) | ((qh[l] >> 2 & 3) << 4)   at 128h + 32 + l
//! q3 = (ql[l] >> 4)       | ((qh[l] >> 4 & 3) << 4)   at 128h + 64 + l
//! q4 = (ql[l + 32] >> 4)  | ((qh[l] >> 6 & 3) << 4)   at 128h + 96 + l
//! x  = d * scales[is + {0,2,4,6}] * (q - 32)
//! ```
//!
//! The lane-to-quant mapping is the nibble order of `ggml-quants.c`, not the
//! `Q4_0` order (which pairs 16-element halves inside one 32-byte group).

use crate::MAX_DIMS;
use crate::ggml::GgmlType;

/// Elements in one K-quant super-block (`QK_K`).
pub const QK_K: usize = 256;

/// Encoded bytes of one Q4_K super-block (256 elements).
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Encoded bytes of one Q6_K super-block (256 elements).
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Elements per Q4_K sub-block.
const Q4_K_SUB_BLOCK: usize = 32;

/// Encoded bytes of the 12 packed Q4_K scales/mins.
const Q4_K_SCALES_BYTES: usize = 12;

/// Reasons a block or tensor cannot be dequantized.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DequantError {
    /// The GGML type has no decoder in this crate.
    UnsupportedType(GgmlType),
    /// The payload is not a whole number of blocks.
    BadBlockLength {
        /// Payload length in bytes.
        len: usize,
        /// Bytes per block for this type.
        block_bytes: usize,
    },
    /// Tensor rank is zero or greater than [`MAX_DIMS`].
    InvalidRank { rank: usize },
    /// A tensor dimension is zero.
    ZeroDimension { axis: usize },
    /// An untrusted element count or byte size overflowed `u64`.
    Overflow { what: &'static str },
    /// The element count is not a whole number of quantization blocks.
    NotBlockAligned { elements: u64, block: u64 },
    /// The payload length is not exactly `blocks * block_bytes`.
    LengthMismatch { expected: u64, actual: u64 },
}

impl std::fmt::Display for DequantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DequantError::UnsupportedType(ty) => {
                write!(f, "no dequantizer for GGML type {}", ty.name())
            }
            DequantError::BadBlockLength { len, block_bytes } => write!(
                f,
                "payload of {len} bytes is not a multiple of block size {block_bytes}"
            ),
            DequantError::InvalidRank { rank } => {
                write!(f, "tensor rank {rank} is outside 1..={MAX_DIMS}")
            }
            DequantError::ZeroDimension { axis } => {
                write!(f, "tensor dimension {axis} is zero")
            }
            DequantError::Overflow { what } => {
                write!(f, "arithmetic overflow while computing {what}")
            }
            DequantError::NotBlockAligned { elements, block } => write!(
                f,
                "{elements} elements are not a multiple of block size {block}"
            ),
            DequantError::LengthMismatch { expected, actual } => {
                write!(f, "expected {expected} payload bytes, got {actual}")
            }
        }
    }
}

impl std::error::Error for DequantError {}

/// Decode an IEEE 754 binary16 bit pattern to `f32`, exactly.
///
/// Matches `GGML_FP16_TO_FP32`: subnormals become scaled integers, and the
/// all-ones exponent maps to infinities and (payload-preserving) NaNs.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    if exponent == 0 {
        if mantissa == 0 {
            // Signed zero.
            return f32::from_bits(sign);
        }
        // Subnormal: mantissa * 2^-24, exactly representable in f32.
        let magnitude = mantissa as f32 * (1.0 / 16_777_216.0);
        return if sign == 0 { magnitude } else { -magnitude };
    }
    if exponent == 0x1f {
        // Infinity or NaN, keeping the payload bits.
        return f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exponent + 127 - 15) << 23) | (mantissa << 13))
}

/// The 6-bit scale and min of Q4_K sub-block `j`, filtered from the 12 packed
/// bytes (`get_scale_min_k4` in `ggml-quants.c`).
fn q4_k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    debug_assert!(j < 8);
    if j < 4 {
        (scales[j] & 0x3f, scales[j + 4] & 0x3f)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Decode one exactly-144-byte Q4_K block.
fn decode_q4_k_block(block: &[u8]) -> [f32; QK_K] {
    debug_assert_eq!(block.len(), Q4_K_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..4 + Q4_K_SCALES_BYTES];
    let qs = &block[16..Q4_K_BLOCK_BYTES];

    let mut out = [0.0f32; QK_K];
    for group in 0..4 {
        let (sc_lo, m_lo) = q4_k_scale_min(scales, 2 * group);
        let (sc_hi, m_hi) = q4_k_scale_min(scales, 2 * group + 1);
        let d_lo = d * f32::from(sc_lo);
        let b_lo = dmin * f32::from(m_lo);
        let d_hi = d * f32::from(sc_hi);
        let b_hi = dmin * f32::from(m_hi);
        let q = &qs[group * Q4_K_SUB_BLOCK..(group + 1) * Q4_K_SUB_BLOCK];
        let base = group * 64;
        for l in 0..Q4_K_SUB_BLOCK {
            out[base + l] = d_lo * f32::from(q[l] & 0x0f) - b_lo;
            out[base + Q4_K_SUB_BLOCK + l] = d_hi * f32::from(q[l] >> 4) - b_hi;
        }
    }
    out
}

/// Decode one exactly-210-byte Q6_K block.
fn decode_q6_k_block(block: &[u8]) -> [f32; QK_K] {
    debug_assert_eq!(block.len(), Q6_K_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];

    let mut out = [0.0f32; QK_K];
    for half in 0..2 {
        let ql = &ql[half * 64..half * 64 + 64];
        let qh = &qh[half * 32..half * 32 + 32];
        let sc = &scales[half * 8..half * 8 + 8];
        let base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let h = qh[l];
            let q1 = (ql[l] & 0x0f) | ((h & 0x03) << 4);
            let q2 = (ql[l + 32] & 0x0f) | (((h >> 2) & 0x03) << 4);
            let q3 = (ql[l] >> 4) | (((h >> 4) & 0x03) << 4);
            let q4 = (ql[l + 32] >> 4) | (((h >> 6) & 0x03) << 4);
            let s = |k: usize| d * f32::from(sc[k] as i8);
            out[base + l] = s(is) * f32::from(q1 as i16 - 32);
            out[base + 32 + l] = s(is + 2) * f32::from(q2 as i16 - 32);
            out[base + 64 + l] = s(is + 4) * f32::from(q3 as i16 - 32);
            out[base + 96 + l] = s(is + 6) * f32::from(q4 as i16 - 32);
        }
    }
    out
}

fn check_block_length(len: usize, block_bytes: usize) -> Result<(), DequantError> {
    if !len.is_multiple_of(block_bytes) {
        return Err(DequantError::BadBlockLength { len, block_bytes });
    }
    Ok(())
}

/// Iterator over Q4_K super-blocks, yielding 256 floats per block.
///
/// Construct with [`Q4KBlocks::new`], which validates that the payload is a
/// whole number of 144-byte blocks. `flatten()` yields element-wise `f32`.
#[derive(Clone, Debug)]
pub struct Q4KBlocks<'a> {
    data: &'a [u8],
}

impl<'a> Q4KBlocks<'a> {
    /// Validate `bytes` and start iterating its Q4_K blocks.
    pub fn new(bytes: &'a [u8]) -> Result<Self, DequantError> {
        check_block_length(bytes.len(), Q4_K_BLOCK_BYTES)?;
        Ok(Self { data: bytes })
    }
}

impl Iterator for Q4KBlocks<'_> {
    type Item = [f32; QK_K];

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.len() < Q4_K_BLOCK_BYTES {
            return None;
        }
        let (block, rest) = self.data.split_at(Q4_K_BLOCK_BYTES);
        self.data = rest;
        Some(decode_q4_k_block(block))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.data.len() / Q4_K_BLOCK_BYTES;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for Q4KBlocks<'_> {}
impl std::iter::FusedIterator for Q4KBlocks<'_> {}

/// Iterator over Q6_K super-blocks, yielding 256 floats per block.
///
/// Construct with [`Q6KBlocks::new`], which validates that the payload is a
/// whole number of 210-byte blocks. `flatten()` yields element-wise `f32`.
#[derive(Clone, Debug)]
pub struct Q6KBlocks<'a> {
    data: &'a [u8],
}

impl<'a> Q6KBlocks<'a> {
    /// Validate `bytes` and start iterating its Q6_K blocks.
    pub fn new(bytes: &'a [u8]) -> Result<Self, DequantError> {
        check_block_length(bytes.len(), Q6_K_BLOCK_BYTES)?;
        Ok(Self { data: bytes })
    }
}

impl Iterator for Q6KBlocks<'_> {
    type Item = [f32; QK_K];

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.len() < Q6_K_BLOCK_BYTES {
            return None;
        }
        let (block, rest) = self.data.split_at(Q6_K_BLOCK_BYTES);
        self.data = rest;
        Some(decode_q6_k_block(block))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.data.len() / Q6_K_BLOCK_BYTES;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for Q6KBlocks<'_> {}
impl std::iter::FusedIterator for Q6KBlocks<'_> {}

/// Dequantize a Q4_K payload to `blocks * 256` floats.
pub fn dequantize_q4_k(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    let blocks = Q4KBlocks::new(bytes)?;
    let mut out = Vec::with_capacity(blocks.len() * QK_K);
    for block in blocks {
        out.extend_from_slice(&block);
    }
    Ok(out)
}

/// Dequantize a Q6_K payload to `blocks * 256` floats.
pub fn dequantize_q6_k(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    let blocks = Q6KBlocks::new(bytes)?;
    let mut out = Vec::with_capacity(blocks.len() * QK_K);
    for block in blocks {
        out.extend_from_slice(&block);
    }
    Ok(out)
}

/// Element count of a tensor shape, rejecting zero rank, zero dims and
/// overflow.
fn tensor_elements(dims: &[u64]) -> Result<u64, DequantError> {
    if dims.is_empty() || dims.len() > MAX_DIMS as usize {
        return Err(DequantError::InvalidRank { rank: dims.len() });
    }
    let mut elements = 1u64;
    for (axis, &dim) in dims.iter().enumerate() {
        if dim == 0 {
            return Err(DequantError::ZeroDimension { axis });
        }
        elements = elements.checked_mul(dim).ok_or(DequantError::Overflow {
            what: "tensor element count",
        })?;
    }
    Ok(elements)
}

/// Dequantize a whole tensor of `ty` with shape `dims` from its encoded bytes.
///
/// Validates the shape (rank 1..=4, non-zero dims, element count is a whole
/// number of quantization blocks) and that `bytes` is exactly the encoded
/// extent, then dispatches to the Q4_K or Q6_K decoder. Other GGML types are
/// rejected: this crate only carries the two reference decoders.
pub fn dequantize_tensor(
    ty: GgmlType,
    dims: &[u64],
    bytes: &[u8],
) -> Result<Vec<f32>, DequantError> {
    match ty {
        GgmlType::Q4K | GgmlType::Q6K => {}
        other => return Err(DequantError::UnsupportedType(other)),
    }
    let elements = tensor_elements(dims)?;
    let block = ty.block_size();
    if elements % block != 0 {
        return Err(DequantError::NotBlockAligned { elements, block });
    }
    let expected =
        (elements / block)
            .checked_mul(ty.block_bytes())
            .ok_or(DequantError::Overflow {
                what: "tensor byte size",
            })?;
    let actual = u64::try_from(bytes.len()).map_err(|_| DequantError::Overflow {
        what: "payload length",
    })?;
    if actual != expected {
        return Err(DequantError::LengthMismatch { expected, actual });
    }
    match ty {
        GgmlType::Q4K => dequantize_q4_k(bytes),
        GgmlType::Q6K => dequantize_q6_k(bytes),
        other => Err(DequantError::UnsupportedType(other)),
    }
}
