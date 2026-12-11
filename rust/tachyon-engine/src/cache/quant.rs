//! Int8 KV block format: affine quantization of one K or V block.
//!
//! # Scope
//!
//! This is the **reference** quantizer for the q8 KV cache: a pure-Rust,
//! allocation-free description of the bytes a kernel would read. There
//! are no MLX arrays, no Metal kernels and no model here. A block is a
//! `block_tokens x kv_heads x head_dim` f32 slab in, and a tight byte buffer
//! out.
//!
//! # Block geometry
//!
//! [`KvQuantFormat::new`] accepts only the two KV block sizes the paged cache
//! uses — 16 or 32 tokens — and, for grouped scales, both canonical element
//! counts — 16 or 32 elements per group. A group never straddles a head: the
//! group size must divide `head_dim`, so group `g` of a head row covers
//! `[g * group_size, (g + 1) * group_size)` of that row.
//!
//! Rows are `row = token * kv_heads + head`, in the same order as the f32
//! source slab, so the payload is a byte-for-byte int8 image of the source.
//!
//! # Exact byte layout
//!
//! ```text
//! block_bytes() = header_len() + payload_len()
//!
//! header:  group_count * entry_bytes     (entry_bytes = 2, or 4 with bias)
//!   entry i at byte  i * entry_bytes:
//!     [0..2]  scale: f16, little-endian
//!     [2..4]  bias:  f16, little-endian   (only when with_bias)
//!
//! payload: elements * 1 byte, i8 two's-complement
//!   element (token t, head h, index d) at
//!     header_len + (t * kv_heads + h) * head_dim + d
//!
//! entry for element (t, h, d):
//!   row   = t * kv_heads + h
//!   group = d / group_size            (0 for PerBlock)
//!   i     = row * groups_per_row + group
//! ```
//!
//! `PerBlock` granularity is one `(scale, bias)` pair for the whole block, so
//! `group_count() == 1`, its header is 2 or 4 bytes, and every element uses
//! entry 0.
//!
//! # Quantization
//!
//! Both directions use the affine map `x ~= scale * q + bias` with `q` in
//! `[-128, 127]`:
//!
//! - `PerBlock` / grouped symmetric: `scale = absmax / 127`, `bias = 0`;
//! - `PerBlock` / grouped affine: `scale = (max - min) / 255`,
//!   `bias = min + 128 * scale`, so `q = -128` is `min` and `q = 127` is
//!   `max`.
//!
//! The fitted scale is rounded **up** to the nearest f16, and the stored
//! (decoded) f16 scale is what the codes are computed with. For affine groups
//! the bias is rounded to f16, and then the scale is re-derived as the
//! smallest f16 scale that still covers `[min, max]` around that *stored*
//! bias; a narrow range far from zero would otherwise lose its bound to the
//! bias's f16 ulp.
//!
//! ## Error bound
//!
//! For a group whose stored scale is non-zero, every element satisfies
//!
//! ```text
//! |x - dequant(quant(x))| <= scale / 2
//! ```
//!
//! where `scale` is [`KvQuantFormat::params`]'s f16-decoded value. A group
//! with zero range (a constant group, or an all-zero symmetric group) stores
//! scale 0 and codes 0 and dequantizes to the f16-rounded `min`, so its error
//! is just that rounding. A non-zero range always keeps a positive scale: the
//! fitted scale is rounded up, so even a range below the f16 grid stores the
//! smallest subnormal.
//!
//! # Failure modes
//!
//! Every geometry, length and value check is a value in [`QuantError`]; the
//! quantizer never panics and never writes partially: a non-finite input is
//! rejected before the destination is touched.

use std::fmt;

/// KV block token counts accepted by [`KvQuantFormat::new`].
pub const BLOCK_TOKENS: [usize; 2] = [16, 32];

/// Elements per quantization group accepted by [`KvQuantFormat::new`].
pub const GROUP_SIZES: [usize; 2] = [16, 32];

/// Bytes of one stored f16 parameter (scale or bias).
pub const PARAM_BYTES: usize = 2;

/// Bytes per quantized element (int8).
pub const ELEMENT_BYTES: usize = 1;

/// A quantized KV block error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantError {
    /// `block_tokens` is not one of [`BLOCK_TOKENS`].
    UnsupportedBlockTokens { tokens: usize },
    /// `kv_heads` or `head_dim` is zero.
    ZeroDimension { what: &'static str },
    /// `group_size` is not one of [`GROUP_SIZES`], or does not divide `head_dim`.
    InvalidGroupSize { group_size: usize, head_dim: usize },
    /// Checked layout arithmetic would overflow `usize`.
    ArithmeticOverflow { what: &'static str },
    /// The source block contains a NaN or an infinity.
    NonFinite { index: usize },
    /// A fitted scale or bias is not representable as f16.
    ParamOverflow { entry: usize },
    /// A slice length does not match the block geometry.
    LengthMismatch {
        slice: &'static str,
        expected: usize,
        got: usize,
    },
    /// A `(row, group)` pair is outside the block.
    GroupOutOfRange {
        row: usize,
        group: usize,
        rows: usize,
        groups: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantError::UnsupportedBlockTokens { tokens } => {
                write!(
                    f,
                    "unsupported quant block size {tokens}: expected 16 or 32 tokens"
                )
            }
            QuantError::ZeroDimension { what } => {
                write!(f, "quant geometry: {what} = 0")
            }
            QuantError::InvalidGroupSize {
                group_size,
                head_dim,
            } => write!(
                f,
                "quant group size {group_size} invalid for head_dim {head_dim}: expected 16 or 32 dividing head_dim"
            ),
            QuantError::ArithmeticOverflow { what } => {
                write!(f, "quant arithmetic overflow: {what}")
            }
            QuantError::NonFinite { index } => {
                write!(f, "quant source element {index} is NaN or infinite")
            }
            QuantError::ParamOverflow { entry } => {
                write!(f, "quant entry {entry}: scale or bias exceeds f16 range")
            }
            QuantError::LengthMismatch {
                slice,
                expected,
                got,
            } => write!(f, "quant {slice} length {got} != expected {expected}"),
            QuantError::GroupOutOfRange {
                row,
                group,
                rows,
                groups,
            } => write!(
                f,
                "quant group (row {row}, group {group}) outside {rows} rows x {groups} groups"
            ),
        }
    }
}

impl std::error::Error for QuantError {}

/// Shorthand for quantized-block operations.
pub type QuantResult<T> = Result<T, QuantError>;

/// Decoded affine parameters of one group: `x ~= scale * q + bias`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantParams {
    /// f16-decoded scale.
    pub scale: f32,
    /// f16-decoded bias (0 in symmetric mode).
    pub bias: f32,
}

impl QuantParams {
    pub const fn new(scale: f32, bias: f32) -> Self {
        Self { scale, bias }
    }

    pub const fn symmetric(scale: f32) -> Self {
        Self { scale, bias: 0.0 }
    }

    /// Saturating affine quantize: `clamp(round((x - bias) / scale), -128, 127)`.
    ///
    /// `round` is half-away-from-zero. A zero scale (a degenerate group) maps
    /// every value to code 0, whose dequantized value is `bias`.
    pub fn quantize_value(self, x: f32) -> i8 {
        if self.scale == 0.0 {
            return 0;
        }
        let v = ((x - self.bias) / self.scale).round();
        v.clamp(-128.0, 127.0) as i8
    }

    /// `scale * q + bias`.
    pub fn dequantize_value(self, q: i8) -> f32 {
        self.scale * q as f32 + self.bias
    }
}

/// Where a block's scale (and bias) lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantGranularity {
    /// One `(scale, bias)` pair for the whole block payload.
    Block,
    /// One `(scale, bias)` pair per `size` consecutive `head_dim` elements.
    Group { size: usize },
}

/// Layout of one int8 KV block: tokens, heads, head width, granularity, bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvQuantFormat {
    block_tokens: usize,
    kv_heads: usize,
    head_dim: usize,
    granularity: QuantGranularity,
    with_bias: bool,
}

impl KvQuantFormat {
    /// Validate a block geometry. Only 16/32-token blocks and 16/32-element
    /// groups are accepted.
    pub fn new(
        block_tokens: usize,
        kv_heads: usize,
        head_dim: usize,
        granularity: QuantGranularity,
        with_bias: bool,
    ) -> QuantResult<Self> {
        if !BLOCK_TOKENS.contains(&block_tokens) {
            return Err(QuantError::UnsupportedBlockTokens {
                tokens: block_tokens,
            });
        }
        if kv_heads == 0 {
            return Err(QuantError::ZeroDimension { what: "kv_heads" });
        }
        if head_dim == 0 {
            return Err(QuantError::ZeroDimension { what: "head_dim" });
        }
        if let QuantGranularity::Group { size } = granularity {
            if !GROUP_SIZES.contains(&size) || head_dim % size != 0 {
                return Err(QuantError::InvalidGroupSize {
                    group_size: size,
                    head_dim,
                });
            }
        }
        let format = Self {
            block_tokens,
            kv_heads,
            head_dim,
            granularity,
            with_bias,
        };
        // Reject geometry whose byte math overflows before anyone allocates.
        format.block_bytes()?;
        Ok(format)
    }

    pub const fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub const fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub const fn granularity(&self) -> QuantGranularity {
        self.granularity
    }

    pub const fn with_bias(&self) -> bool {
        self.with_bias
    }

    /// Token x head rows in one block.
    pub fn rows(&self) -> QuantResult<usize> {
        self.block_tokens
            .checked_mul(self.kv_heads)
            .ok_or(QuantError::ArithmeticOverflow { what: "quant rows" })
    }

    /// Scale groups per head row: 1 for `PerBlock`, else `head_dim / size`.
    pub const fn groups_per_row(&self) -> usize {
        match self.granularity {
            QuantGranularity::Block => 1,
            QuantGranularity::Group { size } => self.head_dim / size,
        }
    }

    /// Total stored `(scale, bias)` entries: one for `PerBlock`, else
    /// `rows * groups_per_row`.
    pub fn group_count(&self) -> QuantResult<usize> {
        match self.granularity {
            QuantGranularity::Block => Ok(1),
            QuantGranularity::Group { .. } => self
                .rows()?
                .checked_mul(self.groups_per_row())
                .ok_or(QuantError::ArithmeticOverflow {
                    what: "quant group count",
                }),
        }
    }

    /// Elements per f32 source block and per payload.
    pub fn elements(&self) -> QuantResult<usize> {
        self.rows()?
            .checked_mul(self.head_dim)
            .ok_or(QuantError::ArithmeticOverflow {
                what: "quant elements",
            })
    }

    /// Bytes of one header entry: f16 scale, plus f16 bias when affine.
    pub const fn entry_bytes(&self) -> usize {
        if self.with_bias {
            PARAM_BYTES * 2
        } else {
            PARAM_BYTES
        }
    }

    /// Bytes of the scale/bias header.
    pub fn header_len(&self) -> QuantResult<usize> {
        self.group_count()?
            .checked_mul(self.entry_bytes())
            .ok_or(QuantError::ArithmeticOverflow {
                what: "quant header bytes",
            })
    }

    /// Bytes of the int8 payload: [`Self::elements`].
    pub fn payload_len(&self) -> QuantResult<usize> {
        self.elements()?
            .checked_mul(ELEMENT_BYTES)
            .ok_or(QuantError::ArithmeticOverflow {
                what: "quant payload bytes",
            })
    }

    /// Bytes of one complete quantized block.
    pub fn block_bytes(&self) -> QuantResult<usize> {
        self.header_len()?
            .checked_add(self.payload_len()?)
            .ok_or(QuantError::ArithmeticOverflow {
                what: "quant block bytes",
            })
    }

    /// Group of element `d` inside one head row (0 for `PerBlock`).
    pub const fn element_group(&self, d: usize) -> usize {
        match self.granularity {
            QuantGranularity::Block => 0,
            QuantGranularity::Group { size } => d / size,
        }
    }

    /// Byte offset of `(row, group)`'s header entry.
    pub fn header_offset(&self, row: usize, group: usize) -> QuantResult<usize> {
        let entry = self.entry_index(row, group)?;
        Ok(entry * self.entry_bytes())
    }

    /// Byte offset of element `d` of `row` inside the payload.
    pub fn payload_offset(&self, row: usize, d: usize) -> QuantResult<usize> {
        self.check_element(row, d)?;
        Ok(self.header_len()? + row * self.head_dim + d)
    }

    fn entry_index(&self, row: usize, group: usize) -> QuantResult<usize> {
        let rows = self.rows()?;
        let groups = self.groups_per_row();
        if row >= rows || group >= groups {
            return Err(QuantError::GroupOutOfRange {
                row,
                group,
                rows,
                groups,
            });
        }
        Ok(match self.granularity {
            QuantGranularity::Block => 0,
            QuantGranularity::Group { .. } => row * groups + group,
        })
    }

    fn check_element(&self, row: usize, d: usize) -> QuantResult<()> {
        let rows = self.rows()?;
        if row >= rows {
            return Err(QuantError::GroupOutOfRange {
                row,
                group: 0,
                rows,
                groups: self.groups_per_row(),
            });
        }
        if d >= self.head_dim {
            return Err(QuantError::GroupOutOfRange {
                row,
                group: d,
                rows,
                groups: self.head_dim,
            });
        }
        Ok(())
    }

    fn check_block_len(&self, len: usize, slice: &'static str) -> QuantResult<()> {
        let expected = self.block_bytes()?;
        if len != expected {
            return Err(QuantError::LengthMismatch {
                slice,
                expected,
                got: len,
            });
        }
        Ok(())
    }

    /// Decoded parameters of `(row, group)`.
    ///
    /// Under `PerBlock` the entry is global, so any in-range `row` reads the
    /// same pair and `group` must be 0.
    pub fn params(&self, block: &[u8], row: usize, group: usize) -> QuantResult<QuantParams> {
        self.check_block_len(block.len(), "block")?;
        let offset = self.header_offset(row, group)?;
        Ok(self.read_entry(block, offset))
    }

    fn read_entry(&self, block: &[u8], offset: usize) -> QuantParams {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[offset], block[offset + 1]]));
        let bias = if self.with_bias {
            f16_bits_to_f32(u16::from_le_bytes([block[offset + 2], block[offset + 3]]))
        } else {
            0.0
        };
        QuantParams::new(scale, bias)
    }

    fn write_entry(&self, block: &mut [u8], entry: usize, params: QuantParams) {
        let offset = entry * self.entry_bytes();
        block[offset..offset + 2].copy_from_slice(&f32_to_f16_bits(params.scale).to_le_bytes());
        if self.with_bias {
            block[offset + 2..offset + 4]
                .copy_from_slice(&f32_to_f16_bits(params.bias).to_le_bytes());
        }
    }

    /// Quantize one f32 block (`block_tokens x kv_heads x head_dim`) into its
    /// exact byte layout.
    ///
    /// All source values are checked for finiteness before any destination
    /// byte is written, so an error leaves `dst` untouched.
    pub fn quantize_block(&self, src: &[f32], dst: &mut [u8]) -> QuantResult<()> {
        let elements = self.elements()?;
        if src.len() != elements {
            return Err(QuantError::LengthMismatch {
                slice: "src",
                expected: elements,
                got: src.len(),
            });
        }
        self.check_block_len(dst.len(), "dst")?;
        for (index, &value) in src.iter().enumerate() {
            if !value.is_finite() {
                return Err(QuantError::NonFinite { index });
            }
        }

        let payload = self.header_len()?;
        match self.granularity {
            QuantGranularity::Block => {
                let params = fit_params(src, self.with_bias, 0)?;
                self.write_entry(dst, 0, params);
                for (index, &value) in src.iter().enumerate() {
                    dst[payload + index] = params.quantize_value(value) as u8;
                }
            }
            QuantGranularity::Group { size } => {
                let rows = self.rows()?;
                let groups = self.groups_per_row();
                for row in 0..rows {
                    let row_base = row * self.head_dim;
                    for group in 0..groups {
                        let start = row_base + group * size;
                        let end = start + size;
                        let entry = row * groups + group;
                        let params = fit_params(&src[start..end], self.with_bias, entry)?;
                        self.write_entry(dst, entry, params);
                        for index in start..end {
                            dst[payload + index] = params.quantize_value(src[index]) as u8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Dequantize one block back to f32 rows.
    pub fn dequantize_block(&self, src: &[u8], dst: &mut [f32]) -> QuantResult<()> {
        let elements = self.elements()?;
        if dst.len() != elements {
            return Err(QuantError::LengthMismatch {
                slice: "dst",
                expected: elements,
                got: dst.len(),
            });
        }
        self.check_block_len(src.len(), "src")?;

        let payload = self.header_len()?;
        match self.granularity {
            QuantGranularity::Block => {
                let params = self.read_entry(src, 0);
                for index in 0..elements {
                    dst[index] = params.dequantize_value(src[payload + index] as i8);
                }
            }
            QuantGranularity::Group { size } => {
                let rows = self.rows()?;
                let groups = self.groups_per_row();
                for row in 0..rows {
                    let row_base = row * self.head_dim;
                    for group in 0..groups {
                        let offset = (row * groups + group) * self.entry_bytes();
                        let params = self.read_entry(src, offset);
                        let start = row_base + group * size;
                        let end = start + size;
                        for index in start..end {
                            dst[index] = params.dequantize_value(src[payload + index] as i8);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Fit symmetric or affine parameters to one group of finite values.
///
/// `entry` only labels which header entry overflowed.
fn fit_params(values: &[f32], with_bias: bool, entry: usize) -> QuantResult<QuantParams> {
    debug_assert!(!values.is_empty());

    if with_bias {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &value in values {
            min = min.min(value);
            max = max.max(value);
        }
        if max <= min {
            return Ok(QuantParams::new(0.0, checked_f16(f16_round(min), entry)?));
        }
        let initial = checked_f16(f16_ceil((max - min) / 255.0), entry)?;
        if initial == 0.0 {
            return Ok(QuantParams::new(0.0, checked_f16(f16_round(min), entry)?));
        }
        let bias = checked_f16(f16_round(min + 128.0 * initial), entry)?;
        // The stored f16 bias moves the endpoints; re-derive the smallest
        // scale that still maps [min, max] into [-128, 127].
        let required = ((max - bias) / 127.0).max((bias - min) / 128.0);
        let scale = checked_f16(f16_ceil(required), entry)?;
        return Ok(QuantParams::new(scale, bias));
    }

    let mut absmax = 0.0f32;
    for &value in values {
        absmax = absmax.max(value.abs());
    }
    if absmax == 0.0 {
        return Ok(QuantParams::symmetric(0.0));
    }
    let scale = checked_f16(f16_ceil(absmax / 127.0), entry)?;
    Ok(QuantParams::symmetric(scale))
}

/// Reject f16 overflow (a NaN/±inf decoded value) with the offending entry.
fn checked_f16(value: f32, entry: usize) -> QuantResult<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QuantError::ParamOverflow { entry })
    }
}

/// Round `value` to the nearest f16 and decode it back.
fn f16_round(value: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(value))
}

/// Smallest f16 value `>= value`; used so a fitted scale never clips the group.
fn f16_ceil(value: f32) -> f32 {
    let mut bits = f32_to_f16_bits(value);
    let decoded = f16_bits_to_f32(bits);
    if decoded.is_finite() && decoded < value {
        bits = if bits & 0x8000 != 0 {
            bits - 1
        } else {
            bits + 1
        };
    }
    f16_bits_to_f32(bits)
}

/// IEEE 754 binary16 encoding of an f32, round-to-nearest-even.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            // Keep the top mantissa bits, but never collapse NaN into inf.
            sign | 0x7c00 | ((mant >> 13) as u16).max(1)
        };
    }

    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }

    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let full = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut kept = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        if rem > half || (rem == half && kept & 1 == 1) {
            kept += 1;
        }
        return sign | kept as u16;
    }

    let half = 1u32 << 12;
    let mut kept = mant >> 13;
    let rem = mant & 0x1fff;
    let mut e = e as u32;
    if rem > half || (rem == half && kept & 1 == 1) {
        kept += 1;
        if kept == 0x400 {
            kept = 0;
            e += 1;
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | kept as u16
}

/// Decode an IEEE 754 binary16 bit pattern to f32 (exact).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1f;
    let mant = (h as u32) & 0x03ff;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // 2^-24 step; mant < 2^10 so the product is exact in f32.
        let value = mant as f32 * (1.0 / 16_777_216.0);
        return if sign != 0 { -value } else { value };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grouped(
        block_tokens: usize,
        kv_heads: usize,
        head_dim: usize,
        size: usize,
        with_bias: bool,
    ) -> KvQuantFormat {
        KvQuantFormat::new(
            block_tokens,
            kv_heads,
            head_dim,
            QuantGranularity::Group { size },
            with_bias,
        )
        .unwrap()
    }

    fn per_block(
        block_tokens: usize,
        kv_heads: usize,
        head_dim: usize,
        with_bias: bool,
    ) -> KvQuantFormat {
        KvQuantFormat::new(
            block_tokens,
            kv_heads,
            head_dim,
            QuantGranularity::Block,
            with_bias,
        )
        .unwrap()
    }

    fn quantize(f: &KvQuantFormat, src: &[f32]) -> Vec<u8> {
        let mut block = vec![0u8; f.block_bytes().unwrap()];
        f.quantize_block(src, &mut block).unwrap();
        block
    }

    fn dequantize(f: &KvQuantFormat, block: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0f32; f.elements().unwrap()];
        f.dequantize_block(block, &mut out).unwrap();
        out
    }

    fn read_u16(block: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes([block[offset], block[offset + 1]])
    }

    fn tolerance(params: QuantParams, x: f32, y: f32) -> f32 {
        params.scale * 0.5 + 4e-7 * (x.abs() + y.abs())
    }

    #[test]
    fn layout_math() {
        let f = grouped(16, 2, 64, 16, false);
        assert_eq!(f.rows().unwrap(), 32);
        assert_eq!(f.groups_per_row(), 4);
        assert_eq!(f.group_count().unwrap(), 128);
        assert_eq!(f.elements().unwrap(), 2048);
        assert_eq!(f.entry_bytes(), 2);
        assert_eq!(f.header_len().unwrap(), 256);
        assert_eq!(f.payload_len().unwrap(), 2048);
        assert_eq!(f.block_bytes().unwrap(), 2304);

        let f = grouped(16, 2, 64, 16, true);
        assert_eq!(f.entry_bytes(), 4);
        assert_eq!(f.header_len().unwrap(), 512);
        assert_eq!(f.block_bytes().unwrap(), 2560);

        let f = per_block(32, 1, 64, true);
        assert_eq!(f.rows().unwrap(), 32);
        assert_eq!(f.group_count().unwrap(), 1);
        assert_eq!(f.header_len().unwrap(), 4);
        assert_eq!(f.payload_len().unwrap(), 2048);
        assert_eq!(f.block_bytes().unwrap(), 2052);

        // Group 32, two heads: two groups per head row.
        let f = grouped(32, 2, 64, 32, false);
        assert_eq!(f.groups_per_row(), 2);
        assert_eq!(f.group_count().unwrap(), 128);
        assert_eq!(f.block_bytes().unwrap(), 128 * 2 + 32 * 2 * 64);
    }

    #[test]
    fn layout_offsets() {
        let f = grouped(16, 2, 64, 16, false);
        assert_eq!(f.header_offset(0, 0).unwrap(), 0);
        assert_eq!(f.header_offset(0, 3).unwrap(), 6);
        assert_eq!(f.header_offset(1, 0).unwrap(), 8);
        assert_eq!(f.header_offset(31, 3).unwrap(), (31 * 4 + 3) * 2);
        assert_eq!(f.payload_offset(0, 0).unwrap(), 256);
        assert_eq!(f.payload_offset(1, 0).unwrap(), 256 + 64);
        assert_eq!(f.payload_offset(31, 63).unwrap(), 256 + 31 * 64 + 63);
        assert_eq!(f.element_group(0), 0);
        assert_eq!(f.element_group(15), 0);
        assert_eq!(f.element_group(16), 1);
        assert_eq!(f.element_group(63), 3);

        let block = per_block(16, 1, 64, true);
        assert_eq!(block.header_offset(0, 0).unwrap(), 0);
        assert_eq!(block.header_offset(15, 0).unwrap(), 0);
        assert_eq!(block.payload_offset(0, 0).unwrap(), 4);
        assert_eq!(block.payload_offset(15, 63).unwrap(), 4 + 15 * 64 + 63);
    }

    #[test]
    fn exact_layout_bytes_symmetric() {
        let f = grouped(16, 1, 64, 16, false);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        // absmax 127 -> scale exactly 1.0 -> codes are the values themselves.
        let values = [
            127.0f32, -127.0, 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0,
            -6.0, 7.0,
        ];
        src[..16].copy_from_slice(&values);

        let block = quantize(&f, &src);
        assert_eq!(block.len(), 128 + 1024);

        // entry 0 = row 0, group 0: f16 1.0 = 0x3C00 little-endian.
        assert_eq!(read_u16(&block, 0), 0x3C00);
        // entry 1 = row 0, group 1 (all zeros): f16 0.0.
        assert_eq!(read_u16(&block, 2), 0x0000);
        // entry 4 = row 1, group 0.
        assert_eq!(read_u16(&block, 8), 0x0000);
        // last entry of the 16x4 header.
        assert_eq!(read_u16(&block, 126), 0x0000);

        assert_eq!(block[128], 0x7F);
        assert_eq!(block[129], 0x81);
        assert_eq!(block[130], 0x00);
        assert_eq!(block[131], 0x01);
        assert_eq!(block[132], 0xFF);
        assert_eq!(block[133], 0x02);
        assert_eq!(block[134], 0xFE);
        // Unused rows are zero bytes.
        assert!(block[128 + 64..].iter().all(|&b| b == 0));

        let params = f.params(&block, 0, 0).unwrap();
        assert_eq!(params, QuantParams::new(1.0, 0.0));
        assert_eq!(f.params(&block, 3, 2).unwrap(), QuantParams::symmetric(0.0));

        let out = dequantize(&f, &block);
        assert_eq!(&out[..16], &values[..]);
        assert!(out[16..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn exact_layout_bytes_affine() {
        let f = grouped(16, 1, 64, 16, true);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        let values = [
            -128.0f32, 127.0, 0.0, -64.0, 64.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0,
            -5.0, 6.0,
        ];
        src[..16].copy_from_slice(&values);

        let block = quantize(&f, &src);
        assert_eq!(block.len(), 256 + 1024);
        // min = -128, max = 127 -> scale 1.0, bias = -128 + 128 = 0.0.
        assert_eq!(read_u16(&block, 0), 0x3C00);
        assert_eq!(read_u16(&block, 2), 0x0000);
        assert_eq!(f.params(&block, 0, 0).unwrap(), QuantParams::new(1.0, 0.0));

        assert_eq!(block[256], 0x80);
        assert_eq!(block[257], 0x7F);
        assert_eq!(block[258], 0x00);
        assert_eq!(block[259], 0xC0);
        assert_eq!(block[260], 0x40);
        assert_eq!(block[261], 0x01);

        let out = dequantize(&f, &block);
        assert_eq!(&out[..16], &values[..]);
        assert!(block[256 + 64..].iter().all(|&b| b == 0));
        assert!(out[16..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn per_block_layout_bytes() {
        let f = per_block(32, 1, 8, true);
        assert_eq!(f.block_bytes().unwrap(), 4 + 256);
        let mut src: Vec<f32> = (0..256).map(|i| (i as f32) - 128.0).collect();
        src[0] = -128.0;
        src[255] = 127.0;
        let block = quantize(&f, &src);
        assert_eq!(block.len(), 260);
        assert_eq!(read_u16(&block, 0), 0x3C00);
        assert_eq!(read_u16(&block, 2), 0x0000);
        assert_eq!(block[4], 0x80);
        assert_eq!(block[259], 0x7F);
        assert_eq!(f.params(&block, 0, 0).unwrap().scale, 1.0);
        let out = dequantize(&f, &block);
        assert_eq!(out, src);
    }

    #[test]
    fn round_trip_error_bound() {
        for &with_bias in &[false, true] {
            for &granularity in &[
                QuantGranularity::Block,
                QuantGranularity::Group { size: 16 },
                QuantGranularity::Group { size: 32 },
            ] {
                let f = KvQuantFormat::new(16, 2, 64, granularity, with_bias).unwrap();
                let mut src = vec![0.0f32; f.elements().unwrap()];
                for (index, value) in src.iter_mut().enumerate() {
                    let row = index / 64;
                    let d = index % 64;
                    let amp = [0.01f32, 1.0, 12.5, 1000.0][row % 4];
                    *value = ((d as f32) * 0.37 - 5.0) * amp;
                }
                let block = quantize(&f, &src);
                let out = dequantize(&f, &block);

                let rows = f.rows().unwrap();
                let groups = f.groups_per_row();
                let group_len = match granularity {
                    QuantGranularity::Block => f.elements().unwrap(),
                    QuantGranularity::Group { size } => size,
                };
                let block_span = matches!(granularity, QuantGranularity::Block);
                for row in 0..rows {
                    for group in 0..groups {
                        if block_span && row > 0 {
                            continue;
                        }
                        let params = f.params(&block, row, group).unwrap();
                        let start = if block_span {
                            0
                        } else {
                            row * 64 + group * group_len
                        };
                        for index in start..start + group_len {
                            let err = (src[index] - out[index]).abs();
                            assert!(
                                err <= tolerance(params, src[index], out[index]),
                                "{granularity:?} bias={with_bias} row={row} group={group} \
                                 index={index} err={err} scale={} bias={}",
                                params.scale,
                                params.bias
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_block() {
        for &with_bias in &[false, true] {
            for &granularity in &[
                QuantGranularity::Block,
                QuantGranularity::Group { size: 16 },
            ] {
                let f = KvQuantFormat::new(16, 2, 64, granularity, with_bias).unwrap();
                let src = vec![0.0f32; f.elements().unwrap()];
                let block = quantize(&f, &src);
                assert!(
                    block.iter().all(|&b| b == 0),
                    "{granularity:?} bias={with_bias}"
                );
                let out = dequantize(&f, &block);
                assert!(out.iter().all(|&v| v == 0.0));
                for row in 0..f.rows().unwrap() {
                    for group in 0..f.groups_per_row() {
                        let params = f.params(&block, row, group).unwrap();
                        assert_eq!(params.scale, 0.0);
                        assert_eq!(params.bias, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_non_finite_before_writing() {
        let f = grouped(16, 1, 64, 16, false);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        src[777] = f32::NAN;
        let mut dst = vec![0xAAu8; f.block_bytes().unwrap()];
        assert_eq!(
            f.quantize_block(&src, &mut dst),
            Err(QuantError::NonFinite { index: 777 })
        );
        assert!(dst.iter().all(|&b| b == 0xAA));

        src[777] = 0.0;
        src[1023] = f32::INFINITY;
        assert_eq!(
            f.quantize_block(&src, &mut dst),
            Err(QuantError::NonFinite { index: 1023 })
        );

        src[1023] = f32::NEG_INFINITY;
        assert_eq!(
            f.quantize_block(&src, &mut dst),
            Err(QuantError::NonFinite { index: 1023 })
        );
        assert!(dst.iter().all(|&b| b == 0xAA));

        // Per-block granularity scans the same way, with entry 0.
        let all = per_block(16, 1, 64, false);
        src[1023] = 0.0;
        src[0] = f32::NAN;
        let mut dst = vec![0xAAu8; all.block_bytes().unwrap()];
        assert_eq!(
            all.quantize_block(&src, &mut dst),
            Err(QuantError::NonFinite { index: 0 })
        );
    }

    #[test]
    fn saturation_clamps() {
        let p = QuantParams::new(1.0, 0.0);
        assert_eq!(p.quantize_value(1000.0), 127);
        assert_eq!(p.quantize_value(-1000.0), -128);
        assert_eq!(p.quantize_value(127.4), 127);
        assert_eq!(p.quantize_value(127.6), 127);
        assert_eq!(p.quantize_value(-128.4), -128);
        assert_eq!(p.quantize_value(-128.6), -128);
        assert_eq!(p.dequantize_value(127), 127.0);
        assert_eq!(p.dequantize_value(-128), -128.0);

        let p = QuantParams::new(2.0, 10.0);
        assert_eq!(p.quantize_value(10.0), 0);
        assert_eq!(p.quantize_value(11.0), 1); // 0.5 rounds away from zero
        assert_eq!(p.quantize_value(9.0), -1);
        assert_eq!(p.quantize_value(264.0), 127);
        assert_eq!(p.quantize_value(-246.0), -128);
        assert_eq!(p.quantize_value(1.0e9), 127);
        assert_eq!(p.quantize_value(-1.0e9), -128);
        assert_eq!(p.dequantize_value(127), 264.0);
        assert_eq!(p.dequantize_value(-128), -246.0);

        // Degenerate zero scale maps to code 0 = bias.
        let zero = QuantParams::new(0.0, 3.5);
        assert_eq!(zero.quantize_value(1.0e30), 0);
        assert_eq!(zero.dequantize_value(0), 3.5);
    }

    #[test]
    fn group_boundaries_are_independent() {
        let f = grouped(16, 1, 64, 16, false);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        let amps = [10.0f32, 0.001, 1000.0, 0.0];
        for d in 0..64 {
            let amp = amps[d / 16];
            src[d] = if d % 16 == 0 {
                amp
            } else {
                amp * ((d % 16) as f32) / 16.0
            };
        }

        let block = quantize(&f, &src);
        let p0 = f.params(&block, 0, 0).unwrap();
        let p1 = f.params(&block, 0, 1).unwrap();
        let p2 = f.params(&block, 0, 2).unwrap();
        let p3 = f.params(&block, 0, 3).unwrap();
        assert_eq!(p0.scale, f16_ceil(10.0 / 127.0));
        assert_eq!(p1.scale, f16_ceil(0.001 / 127.0));
        assert_eq!(p2.scale, f16_ceil(1000.0 / 127.0));
        assert_eq!(p3.scale, 0.0);
        assert!(p1.scale * 1000.0 < p0.scale);

        // The tiny group keeps full relative precision despite the huge group
        // in the same head row: groups are not folded per head or per row.
        let out = dequantize(&f, &block);
        for d in 16..32 {
            let err = (src[d] - out[d]).abs();
            assert!(err <= p1.scale * 0.5, "d={d} err={err} scale={}", p1.scale);
        }
        for d in 32..48 {
            let err = (src[d] - out[d]).abs();
            assert!(err <= p2.scale * 0.5, "d={d} err={err} scale={}", p2.scale);
        }
        // Rows 1.. are untouched zeros.
        for row in 1..f.rows().unwrap() {
            for group in 0..f.groups_per_row() {
                assert_eq!(f.params(&block, row, group).unwrap().scale, 0.0);
            }
        }

        // Payload ranges follow head_dim groups, never shared across heads.
        let two_heads = grouped(16, 2, 64, 16, false);
        let header = two_heads.header_len().unwrap();
        assert_eq!(header, 32 * 4 * 2);
        assert_eq!(two_heads.payload_offset(0, 15).unwrap(), header + 15);
        assert_eq!(two_heads.payload_offset(0, 16).unwrap(), header + 16);
        assert_eq!(two_heads.payload_offset(1, 0).unwrap(), header + 64);
        assert_eq!(two_heads.elements().unwrap(), 16 * 2 * 64);
    }

    #[test]
    fn affine_range_far_from_zero_keeps_bound() {
        // A 1.0-wide range at 60008, where the f16 bias ulp is 32. A scale
        // fitted around the ideal bias and kept as-is would clamp every
        // element; the stored-bias re-derivation keeps the bound instead.
        let f = grouped(16, 1, 64, 16, true);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        for d in 0..16 {
            src[d] = 60_008.0 + (d as f32) / 15.0;
        }
        let block = quantize(&f, &src);
        let params = f.params(&block, 0, 0).unwrap();
        assert!(params.scale > 0.0);
        assert!(params.scale.is_finite());
        let out = dequantize(&f, &block);
        for d in 0..16 {
            let err = (src[d] - out[d]).abs();
            assert!(
                err <= tolerance(params, src[d], out[d]),
                "d={d} err={err} scale={} bias={}",
                params.scale,
                params.bias
            );
        }

        // The un-rescaled parameterization violates its own scale/2 bound.
        let naive_scale = f16_ceil((60_009.0 - 60_008.0) / 255.0);
        let naive_bias = f16_round(60_008.0 + 128.0 * naive_scale);
        let naive = QuantParams::new(naive_scale, naive_bias);
        let worst = (0..16)
            .map(|d| (src[d] - naive.dequantize_value(naive.quantize_value(src[d]))).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > naive_scale * 0.5,
            "naive worst {worst} scale {naive_scale}"
        );
        assert!(params.scale > naive_scale);

        // Codes stay inside [-128, 127] without clipping the data.
        let payload = f.header_len().unwrap();
        let codes: Vec<i8> = block[payload..payload + 16]
            .iter()
            .map(|&b| b as i8)
            .collect();
        assert!(codes.iter().all(|&q| (-128..=127).contains(&(q as i32))));
    }

    #[test]
    fn property_random_blocks_round_trip() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn unit(&mut self) -> f32 {
                let bits = (self.next_u64() >> 40) as u32; // 24 bits
                bits as f32 / 16_777_216.0
            }
            fn range(&mut self, lo: f32, hi: f32) -> f32 {
                lo + (hi - lo) * self.unit()
            }
        }

        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut cases = 0usize;
        for &block_tokens in &[16usize, 32] {
            for &granularity in &[
                QuantGranularity::Block,
                QuantGranularity::Group { size: 16 },
                QuantGranularity::Group { size: 32 },
            ] {
                for &with_bias in &[false, true] {
                    for &magnitude in &[1e-3f32, 1.0, 100.0] {
                        let f = KvQuantFormat::new(block_tokens, 2, 64, granularity, with_bias)
                            .unwrap();
                        let elements = f.elements().unwrap();
                        let block_bytes = f.block_bytes().unwrap();
                        let rows = f.rows().unwrap();
                        let groups = f.groups_per_row();
                        let group_len = match granularity {
                            QuantGranularity::Block => elements,
                            QuantGranularity::Group { size } => size,
                        };
                        let block_span = matches!(granularity, QuantGranularity::Block);
                        for _ in 0..3 {
                            let mut src = vec![0.0f32; elements];
                            for value in src.iter_mut() {
                                *value = rng.range(-0.5, 1.0) * magnitude
                                    + rng.range(-0.25, 0.25) * magnitude;
                            }
                            let block = quantize(&f, &src);
                            assert_eq!(block.len(), block_bytes);
                            let out = dequantize(&f, &block);
                            assert!(out.iter().all(|v| v.is_finite()));
                            assert_eq!(out.len(), elements);

                            for row in 0..rows {
                                for group in 0..groups {
                                    if block_span && row > 0 {
                                        continue;
                                    }
                                    let params = f.params(&block, row, group).unwrap();
                                    assert!(params.scale.is_finite());
                                    assert!(params.bias.is_finite());
                                    let start = if block_span {
                                        0
                                    } else {
                                        row * f.head_dim() + group * group_len
                                    };
                                    for index in start..start + group_len {
                                        if params.scale == 0.0 {
                                            // Degenerate group: codes are 0, value is the bias.
                                            assert_eq!(out[index], params.bias);
                                            continue;
                                        }
                                        assert!(params.scale > 0.0);
                                        let err = (src[index] - out[index]).abs();
                                        assert!(
                                            err <= tolerance(params, src[index], out[index]),
                                            "{granularity:?} bias={with_bias} mag={magnitude} \
                                             row={row} group={group} index={index} \
                                             err={err} scale={}",
                                            params.scale
                                        );
                                    }
                                }
                            }
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases >= 100, "only {cases} property cases");
    }

    #[test]
    fn quantize_is_deterministic() {
        let f = grouped(16, 2, 64, 16, true);
        let src: Vec<f32> = (0..f.elements().unwrap())
            .map(|i| ((i as f32) * 0.013).sin() * 3.0)
            .collect();
        let first = quantize(&f, &src);
        let second = quantize(&f, &src);
        assert_eq!(first, second);
    }

    #[test]
    fn f16_encoding_matches_ieee754_binary16() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7C00, 0x7C00);
        assert_ne!(f32_to_f16_bits(f32::NAN) & 0x03FF, 0);
        assert_eq!(f32_to_f16_bits(5.960_464_5e-8), 0x0001);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // tie -> even -> overflow
        assert_eq!(f32_to_f16_bits(1.0e30), 0x7C00);

        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());

        // Round trips through every finite f16 pattern.
        for bits in 0u16..0x7C00 {
            let decoded = f16_bits_to_f32(bits);
            assert_eq!(f32_to_f16_bits(decoded), bits, "bits {bits:#06x}");
        }

        // Round to nearest even at 1.0 (ulp 2^-10).
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(
            f32_to_f16_bits(1.0 + 2f32.powi(-11) + 2f32.powi(-20)),
            0x3C01
        );
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-10)), 0x3C01);

        // f16_ceil never rounds down and never exceeds one ulp.
        assert_eq!(f16_ceil(1.0), 1.0);
        assert_eq!(f16_ceil(0.0), 0.0);
        for bits in 1u32..1000 {
            let x = (bits as f32) * 0.0037;
            let up = f16_ceil(x);
            assert!(up >= x, "x={x} up={up}");
            assert!(up - x <= 2f32.powi(-10) * up + 1e-7, "x={x} up={up}");
        }
    }

    #[test]
    fn layout_errors() {
        assert_eq!(
            KvQuantFormat::new(8, 1, 64, QuantGranularity::Block, false),
            Err(QuantError::UnsupportedBlockTokens { tokens: 8 })
        );
        assert_eq!(
            KvQuantFormat::new(64, 1, 64, QuantGranularity::Block, false),
            Err(QuantError::UnsupportedBlockTokens { tokens: 64 })
        );
        assert_eq!(
            KvQuantFormat::new(16, 0, 64, QuantGranularity::Block, false),
            Err(QuantError::ZeroDimension { what: "kv_heads" })
        );
        assert_eq!(
            KvQuantFormat::new(16, 1, 0, QuantGranularity::Block, false),
            Err(QuantError::ZeroDimension { what: "head_dim" })
        );
        assert_eq!(
            KvQuantFormat::new(16, 1, 64, QuantGranularity::Group { size: 8 }, false),
            Err(QuantError::InvalidGroupSize {
                group_size: 8,
                head_dim: 64
            })
        );
        assert_eq!(
            KvQuantFormat::new(16, 1, 64, QuantGranularity::Group { size: 0 }, false),
            Err(QuantError::InvalidGroupSize {
                group_size: 0,
                head_dim: 64
            })
        );
        assert_eq!(
            KvQuantFormat::new(16, 1, 24, QuantGranularity::Group { size: 16 }, false),
            Err(QuantError::InvalidGroupSize {
                group_size: 16,
                head_dim: 24
            })
        );
        assert!(matches!(
            KvQuantFormat::new(16, usize::MAX, 64, QuantGranularity::Block, false),
            Err(QuantError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn slice_and_group_errors() {
        let f = grouped(16, 1, 64, 16, false);
        let elements = f.elements().unwrap();
        let bytes = f.block_bytes().unwrap();
        let src = vec![0.0f32; elements];
        let mut dst = vec![0u8; bytes];

        assert_eq!(
            f.quantize_block(&src[..elements - 1], &mut dst),
            Err(QuantError::LengthMismatch {
                slice: "src",
                expected: elements,
                got: elements - 1
            })
        );
        assert_eq!(
            f.quantize_block(&src, &mut dst[..bytes - 1]),
            Err(QuantError::LengthMismatch {
                slice: "dst",
                expected: bytes,
                got: bytes - 1
            })
        );
        let mut out = vec![0.0f32; elements];
        assert_eq!(
            f.dequantize_block(&dst[..bytes - 1], &mut out),
            Err(QuantError::LengthMismatch {
                slice: "src",
                expected: bytes,
                got: bytes - 1
            })
        );
        assert_eq!(
            f.dequantize_block(&dst, &mut out[..elements - 1]),
            Err(QuantError::LengthMismatch {
                slice: "dst",
                expected: elements,
                got: elements - 1
            })
        );

        assert_eq!(
            f.params(&dst, 16, 0),
            Err(QuantError::GroupOutOfRange {
                row: 16,
                group: 0,
                rows: 16,
                groups: 4
            })
        );
        assert_eq!(
            f.params(&dst, 0, 4),
            Err(QuantError::GroupOutOfRange {
                row: 0,
                group: 4,
                rows: 16,
                groups: 4
            })
        );
        assert_eq!(
            f.payload_offset(0, 64),
            Err(QuantError::GroupOutOfRange {
                row: 0,
                group: 64,
                rows: 16,
                groups: 64
            })
        );
        assert_eq!(
            f.params(&dst[..10], 0, 0),
            Err(QuantError::LengthMismatch {
                slice: "block",
                expected: bytes,
                got: 10
            })
        );
    }

    #[test]
    fn param_overflow_is_reported() {
        let f = grouped(16, 1, 64, 16, false);
        let mut src = vec![0.0f32; f.elements().unwrap()];
        src[0] = 3.0e38;
        let mut dst = vec![0u8; f.block_bytes().unwrap()];
        assert_eq!(
            f.quantize_block(&src, &mut dst),
            Err(QuantError::ParamOverflow { entry: 0 })
        );

        // A far-away group reports its own entry index.
        let mut src = vec![0.0f32; f.elements().unwrap()];
        src[16] = 3.0e38;
        assert_eq!(
            f.quantize_block(&src, &mut dst),
            Err(QuantError::ParamOverflow { entry: 1 })
        );

        let affine = grouped(16, 1, 64, 16, true);
        let mut src = vec![0.0f32; affine.elements().unwrap()];
        src[0] = -3.0e38;
        src[1] = 3.0e38;
        let mut dst = vec![0u8; affine.block_bytes().unwrap()];
        assert_eq!(
            affine.quantize_block(&src, &mut dst),
            Err(QuantError::ParamOverflow { entry: 0 })
        );
    }

    #[test]
    fn constant_and_tiny_groups_are_safe() {
        // A constant group: zero range, scale 0, code 0, value = f16(min).
        let f = grouped(16, 1, 64, 16, true);
        let mut src = vec![0.25f32; f.elements().unwrap()];
        src[..16].fill(0.25);
        let block = quantize(&f, &src);
        let params = f.params(&block, 0, 0).unwrap();
        assert_eq!(params.scale, 0.0);
        assert_eq!(params.bias, 0.25);
        let out = dequantize(&f, &block);
        assert_eq!(&out[..16], &[0.25f32; 16]);
        assert!(
            block[f.header_len().unwrap()..f.header_len().unwrap() + 16]
                .iter()
                .all(|&b| b == 0)
        );

        // A non-zero range below the f16 scale grid: the scale rounds up to
        // the smallest subnormal, so codes are not all zero and the bound holds.
        let mut src = vec![0.0f32; f.elements().unwrap()];
        for d in 0..16 {
            src[d] = 0.25 + (d as f32) * 1e-9;
        }
        let block = quantize(&f, &src);
        let params = f.params(&block, 0, 0).unwrap();
        assert_eq!(params.scale, 5.960_464_5e-8); // 2^-24
        let out = dequantize(&f, &block);
        for d in 0..16 {
            assert!(
                (src[d] - out[d]).abs() <= params.scale * 0.5 + f32::EPSILON * 0.25,
                "d={d} src={} out={}",
                src[d],
                out[d]
            );
        }
    }
}
