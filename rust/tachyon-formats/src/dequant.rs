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

/// Elements in one Q8_0 or IQ4_NL block (`QK8_0`, `QK4_NL`).
pub const QK_32: usize = 32;

/// Encoded bytes of one Q8_0 block (32 elements).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Encoded bytes of one Q5_K super-block (256 elements).
pub const Q5_K_BLOCK_BYTES: usize = 176;

/// Encoded bytes of one IQ4_NL block (32 elements).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Encoded bytes of one IQ4_XS super-block (256 elements).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Non-linear 4-bit lookup table shared by IQ4_NL and IQ4_XS (`kvalues_iq4nl` in `ggml-common.h`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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

/// Decode a bfloat16 bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Decode one exactly-34-byte Q8_0 block.
#[inline]
pub fn decode_q8_0_block(block: &[u8]) -> [f32; QK_32] {
    debug_assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; QK_32];
    for j in 0..QK_32 {
        out[j] = f32::from(block[2 + j] as i8) * d;
    }
    out
}

/// Decode one exactly-18-byte IQ4_NL block.
#[inline]
pub fn decode_iq4_nl_block(block: &[u8]) -> [f32; QK_32] {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..18];
    let mut out = [0.0f32; QK_32];
    for j in 0..16 {
        let q = qs[j];
        out[j] = d * f32::from(KVALUES_IQ4NL[(q & 0x0f) as usize]);
        out[j + 16] = d * f32::from(KVALUES_IQ4NL[(q >> 4) as usize]);
    }
    out
}

/// Decode one exactly-176-byte Q5_K super-block.
pub fn decode_q5_k_block(block: &[u8]) -> [f32; QK_K] {
    debug_assert_eq!(block.len(), Q5_K_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut out = [0.0f32; QK_K];
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for group in 0..4 {
        let (sc_lo, m_lo) = q4_k_scale_min(scales, 2 * group);
        let (sc_hi, m_hi) = q4_k_scale_min(scales, 2 * group + 1);
        let d_lo = d * f32::from(sc_lo);
        let b_lo = dmin * f32::from(m_lo);
        let d_hi = d * f32::from(sc_hi);
        let b_hi = dmin * f32::from(m_hi);
        let q = &qs[group * 32..(group + 1) * 32];
        let base = group * 64;
        for l in 0..32 {
            let lo = (q[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
            let hi = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[base + l] = d_lo * f32::from(lo) - b_lo;
            out[base + 32 + l] = d_hi * f32::from(hi) - b_hi;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
    out
}

/// Decode one exactly-136-byte IQ4_XS super-block.
pub fn decode_iq4_xs_block(block: &[u8]) -> [f32; QK_K] {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    let mut out = [0.0f32; QK_K];
    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
            | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
        let dl = d * ((ls - 32) as f32);
        let q = &qs[ib * 16..(ib + 1) * 16];
        let base = ib * 32;
        for j in 0..16 {
            out[base + j] = dl * f32::from(KVALUES_IQ4NL[(q[j] & 0x0f) as usize]);
            out[base + 16 + j] = dl * f32::from(KVALUES_IQ4NL[(q[j] >> 4) as usize]);
        }
    }
    out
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

/// Dequantize a Q8_0 payload to `blocks * 32` floats.
pub fn dequantize_q8_0(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    check_block_length(bytes.len(), Q8_0_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity((bytes.len() / Q8_0_BLOCK_BYTES) * QK_32);
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        out.extend_from_slice(&decode_q8_0_block(block));
    }
    Ok(out)
}

/// Dequantize a Q5_K payload to `blocks * 256` floats.
pub fn dequantize_q5_k(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    check_block_length(bytes.len(), Q5_K_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity((bytes.len() / Q5_K_BLOCK_BYTES) * QK_K);
    for block in bytes.as_chunks::<Q5_K_BLOCK_BYTES>().0 {
        out.extend_from_slice(&decode_q5_k_block(block));
    }
    Ok(out)
}

/// Dequantize an IQ4_NL payload to `blocks * 32` floats.
pub fn dequantize_iq4_nl(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    check_block_length(bytes.len(), IQ4_NL_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity((bytes.len() / IQ4_NL_BLOCK_BYTES) * QK_32);
    for block in bytes.as_chunks::<IQ4_NL_BLOCK_BYTES>().0 {
        out.extend_from_slice(&decode_iq4_nl_block(block));
    }
    Ok(out)
}

/// Dequantize an IQ4_XS payload to `blocks * 256` floats.
pub fn dequantize_iq4_xs(bytes: &[u8]) -> Result<Vec<f32>, DequantError> {
    check_block_length(bytes.len(), IQ4_XS_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity((bytes.len() / IQ4_XS_BLOCK_BYTES) * QK_K);
    for block in bytes.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
        out.extend_from_slice(&decode_iq4_xs_block(block));
    }
    Ok(out)
}

/// Dequantize one row of `ty` directly into `out` (`out.len()` must be a multiple of `ty.block_size()`).
pub fn dequantize_row_into(
    ty: GgmlType,
    bytes: &[u8],
    out: &mut [f32],
) -> Result<(), DequantError> {
    let block = ty.block_size() as usize;
    if !out.len().is_multiple_of(block) {
        return Err(DequantError::NotBlockAligned {
            elements: out.len() as u64,
            block: block as u64,
        });
    }
    let expected = (out.len() / block) * ty.block_bytes() as usize;
    if bytes.len() != expected {
        return Err(DequantError::LengthMismatch {
            expected: expected as u64,
            actual: bytes.len() as u64,
        });
    }
    match ty {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Bf16 => {
            for (dst, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_32>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_q8_0_block(blk));
            }
        }
        GgmlType::Iq4Nl => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_32>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<IQ4_NL_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_iq4_nl_block(blk));
            }
        }
        GgmlType::Q4K => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_K>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_q4_k_block(blk));
            }
        }
        GgmlType::Q5K => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_K>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q5_K_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_q5_k_block(blk));
            }
        }
        GgmlType::Q6K => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_K>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q6_K_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_q6_k_block(blk));
            }
        }
        GgmlType::Iq4Xs => {
            for (dst, blk) in out
                .as_chunks_mut::<QK_K>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<IQ4_XS_BLOCK_BYTES>().0)
            {
                dst.copy_from_slice(&decode_iq4_xs_block(blk));
            }
        }
        other => return Err(DequantError::UnsupportedType(other)),
    }
    Ok(())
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
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::Bf16
        | GgmlType::Q8_0
        | GgmlType::Iq4Nl
        | GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::Iq4Xs => {}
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
    let mut out = vec![0.0f32; elements as usize];
    dequantize_row_into(ty, bytes, &mut out)?;
    Ok(out)
}
