//! Hand-built Q4_K/Q6_K blocks, absolute-value pins, round-trip checks and
//! property tests for the reference decoders.
//!
//! The crate has no quantizer, so the encoders in this file independently pin
//! the on-disk layouts documented in `tachyon_formats::dequant`. Expected
//! values are either literal constants (known-value tests) or derived from the
//! pre-encoding quantities (property tests), never from the decoder output.

#![forbid(unsafe_code)]

use tachyon_formats::dequant::f16_to_f32;
use tachyon_formats::{
    DequantError, GgmlType, Q4_K_BLOCK_BYTES, Q4KBlocks, Q6_K_BLOCK_BYTES, Q6KBlocks, QK_K,
    dequantize_q4_k, dequantize_q6_k, dequantize_tensor,
};

// ------------------------------------------------------------------ helpers

/// splitmix64: deterministic, dependency-free source of test bytes.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }

    /// Any half-precision bit pattern whose exponent is not all ones.
    fn finite_f16(&mut self) -> u16 {
        loop {
            let bits = self.next_u64() as u16;
            if (bits >> 10) & 0x1f != 0x1f {
                return bits;
            }
        }
    }
}

/// Pack the 8 six-bit scales and mins exactly as `ggml-quants.c` does.
fn pack_q4_k_scales(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    for i in 0..8 {
        assert!(sc[i] < 64, "scale {i} is not six-bit");
        assert!(m[i] < 64, "min {i} is not six-bit");
    }
    let mut out = [0u8; 12];
    for j in 0..4 {
        // low six bits of scales[j]/[j+4]; high two bits carry the upper bits
        // of sub-blocks j+4.
        out[j] = (sc[j] & 0x3f) | ((sc[j + 4] >> 4) << 6);
        out[j + 4] = (m[j] & 0x3f) | ((m[j + 4] >> 4) << 6);
        out[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    out
}

fn encode_q4_k_block(
    d_bits: u16,
    dmin_bits: u16,
    sc: &[u8; 8],
    m: &[u8; 8],
    qs: &[u8; 128],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(Q4_K_BLOCK_BYTES);
    out.extend_from_slice(&d_bits.to_le_bytes());
    out.extend_from_slice(&dmin_bits.to_le_bytes());
    out.extend_from_slice(&pack_q4_k_scales(sc, m));
    out.extend_from_slice(qs);
    assert_eq!(out.len(), Q4_K_BLOCK_BYTES);
    out
}

fn encode_q6_k_block(d_bits: u16, ql: &[u8; 128], qh: &[u8; 64], sc: &[i8; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(Q6_K_BLOCK_BYTES);
    out.extend_from_slice(ql);
    out.extend_from_slice(qh);
    for s in sc {
        out.push(*s as u8);
    }
    out.extend_from_slice(&d_bits.to_le_bytes());
    assert_eq!(out.len(), Q6_K_BLOCK_BYTES);
    out
}

/// Pack 256 six-bit quants into the ql/qh layout (inverse of the decoder).
fn pack_q6_k_quants(q: &[u8; 256]) -> ([u8; 128], [u8; 64]) {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for h in 0..2 {
        for l in 0..32 {
            let base = 128 * h + l;
            let q1 = q[base];
            let q2 = q[base + 32];
            let q3 = q[base + 64];
            let q4 = q[base + 96];
            ql[64 * h + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
            ql[64 * h + l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
            qh[32 * h + l] = ((q1 >> 4) & 0x03)
                | (((q2 >> 4) & 0x03) << 2)
                | (((q3 >> 4) & 0x03) << 4)
                | (((q4 >> 4) & 0x03) << 6);
        }
    }
    (ql, qh)
}

fn assert_same(got: f32, want: f32, ctx: &str) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{ctx}: got {got}, want {want}"
    );
}

// ------------------------------------------------------------------- fp16

#[test]
fn fp16_decoding_matches_ieee_half() {
    let exact: [(u16, f32); 10] = [
        (0x0000, 0.0),
        (0x8000, -0.0),
        (0x3c00, 1.0),
        (0xbc00, -1.0),
        (0x3800, 0.5),
        (0x4000, 2.0),
        (0x7bff, 65504.0),
        (0x7c00, f32::INFINITY),
        (0xfc00, f32::NEG_INFINITY),
        (0x0400, 1.0 / 16384.0),
    ];
    for (bits, want) in exact {
        assert_same(f16_to_f32(bits), want, &format!("half {bits:#06x}"));
    }
    // Smallest and largest subnormals: mantissa * 2^-24.
    assert_same(f16_to_f32(0x0001), 1.0 / 16_777_216.0, "smallest subnormal");
    assert_same(
        f16_to_f32(0x03ff),
        1023.0 / 16_777_216.0,
        "largest subnormal",
    );
    // NaNs keep their payload and sign.
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!(f16_to_f32(0xfe01).is_nan());
    assert!(f16_to_f32(0xfe01).is_sign_negative());
}

// ------------------------------------------------------------------- Q4_K

#[test]
fn q4_k_known_values_pin_scale_and_min() {
    // d = 1.0, dmin = 0.5, every sub-block sc = 1, m = 1, every byte 0x32.
    let qs = [0x32u8; 128];
    let block = encode_q4_k_block(0x3c00, 0x3800, &[1; 8], &[1; 8], &qs);
    let out = dequantize_q4_k(&block).unwrap();
    assert_eq!(out.len(), QK_K);
    // Low nibble 2 -> 1*2 - 0.5 = 1.5; high nibble 3 -> 3 - 0.5 = 2.5.
    for group in 0..4 {
        for l in 0..QK_K / 8 {
            assert_same(out[64 * group + l], 1.5, "low half");
            assert_same(out[64 * group + 32 + l], 2.5, "high half");
        }
    }
    assert_same(out[31], 1.5, "end of first low half");
    assert_same(out[32], 2.5, "start of first high half");
    assert_same(out[255], 2.5, "last element");
}

#[test]
fn q4_k_six_bit_scales_and_mins_unpack() {
    // d = 0.5, dmin = 0.25; scales and mins spanning the full 6-bit range
    // exercise the high bits stored in scales[0..4]/[4..8].
    let sc: [u8; 8] = [1, 2, 3, 4, 5, 63, 62, 61];
    let m: [u8; 8] = [0, 1, 2, 3, 62, 63, 63, 0];
    let qs = [0x33u8; 128]; // low nibble 3, high nibble 3
    let block = encode_q4_k_block(0x3800, 0x3400, &sc, &m, &qs);
    let out = dequantize_q4_k(&block).unwrap();

    // value = 0.5*3*sc[j] - 0.25*m[j], exact multiples of 0.25.
    let want: [f32; 8] = [
        1.5,
        3.0 - 0.25,
        4.5 - 0.5,
        6.0 - 0.75,
        7.5 - 15.5,
        94.5 - 15.75,
        93.0 - 15.75,
        91.5,
    ];
    for group in 0..4 {
        for l in 0..32 {
            assert_same(out[64 * group + l], want[2 * group], "low sub-block");
            assert_same(
                out[64 * group + 32 + l],
                want[2 * group + 1],
                "high sub-block",
            );
        }
    }
    assert_same(out[0], 1.5, "j=0");
    assert_same(out[32], 2.75, "j=1");
    assert_same(out[64], 4.0, "j=2");
    assert_same(out[96], 5.25, "j=3");
    assert_same(out[128], -8.0, "j=4");
    assert_same(out[160], 78.75, "j=5");
    assert_same(out[192], 77.25, "j=6");
    assert_same(out[224], 91.5, "j=7");
}

#[test]
fn q4_k_nibble_order_and_group_offsets() {
    // d = dmin = 1, sc = 1, m = 0. One low/high nibble pair per group.
    let mut qs = [0u8; 128];
    qs[0] = 0x21; // elements 0 = 1, 32 = 2
    qs[32] = 0x43; // elements 64 = 3, 96 = 4
    qs[64] = 0x65; // elements 128 = 5, 160 = 6
    qs[96] = 0x87; // elements 192 = 7, 224 = 8
    let block = encode_q4_k_block(0x3c00, 0x3c00, &[1; 8], &[0; 8], &qs);
    let out = dequantize_q4_k(&block).unwrap();

    let mut want = [0.0f32; QK_K];
    for group in 0..4 {
        want[64 * group] = (2 * group + 1) as f32;
        want[64 * group + 32] = (2 * group + 2) as f32;
    }
    for (idx, (got, want)) in out.iter().zip(want).enumerate() {
        assert_same(*got, want, &format!("element {idx}"));
    }
}

#[test]
fn q4_k_min_subtracts_from_both_halves() {
    // sc = 0 and qs = 0 leave x = -dmin*m for every sub-block.
    let m: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 63];
    let block = encode_q4_k_block(0x3c00, 0x3800, &[0; 8], &m, &[0u8; 128]);
    let out = dequantize_q4_k(&block).unwrap();
    let want: [f32; 8] = [-0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -31.5];
    for group in 0..4 {
        for l in 0..32 {
            assert_same(out[64 * group + l], want[2 * group], "low half min");
            assert_same(
                out[64 * group + 32 + l],
                want[2 * group + 1],
                "high half min",
            );
        }
    }
    assert_same(out[224], -31.5, "last sub-block min");
    assert_same(out[255], -31.5, "last element min");
}

#[test]
fn q4_k_exact_reconstruction_of_grid_values() {
    // Value-first round trip: d = dmin = 0.25, sc = 1, m = 2 gives a grid
    // x = 0.25*q - 0.5. Pick a target grid value, quantize it, decode it back.
    let d_bits = 0x3400u16; // 0.25
    let mut rng = Rng::new(0x5151_2024);
    let mut qs = [0u8; 128];
    let mut want = [0.0f32; QK_K];
    for group in 0..4 {
        for l in 0..32 {
            let q_lo = rng.below(16) as u8;
            let q_hi = rng.below(16) as u8;
            qs[32 * group + l] = q_lo | (q_hi << 4);
            let v_lo = 0.25 * f32::from(q_lo) - 0.5;
            let v_hi = 0.25 * f32::from(q_hi) - 0.5;
            want[64 * group + l] = v_lo;
            want[64 * group + 32 + l] = v_hi;
        }
    }
    let block = encode_q4_k_block(d_bits, d_bits, &[1; 8], &[2; 8], &qs);
    let out = dequantize_q4_k(&block).unwrap();
    for (idx, (got, want)) in out.iter().zip(want).enumerate() {
        assert_same(*got, want, &format!("round-trip element {idx}"));
    }
}

// ------------------------------------------------------------------- Q6_K

#[test]
fn q6_k_known_values_pin_nibble_and_scale_order() {
    // d = 1, all scales 1, ql low nibble 1 / high nibble 2, qh zero.
    let ql = [0x21u8; 128];
    let qh = [0u8; 64];
    let block = encode_q6_k_block(0x3c00, &ql, &qh, &[1; 16]);
    let out = dequantize_q6_k(&block).unwrap();
    assert_eq!(out.len(), QK_K);
    for half in 0..2 {
        for l in 0..32 {
            assert_same(out[128 * half + l], -31.0, "q1");
            assert_same(out[128 * half + 32 + l], -31.0, "q2");
            assert_same(out[128 * half + 64 + l], -30.0, "q3");
            assert_same(out[128 * half + 96 + l], -30.0, "q4");
        }
    }
    assert_same(out[0], -31.0, "first element");
    assert_same(out[255], -30.0, "last element");
}

#[test]
fn q6_k_upper_bits_and_scale_indices() {
    // ql = 0 and qh = 0xff gives q = 48 for all four lanes, so x = 16*sc.
    // Negative scales in the second half pin the int8 cast.
    let sc: [i8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -8, 8, 8, 8];
    let block = encode_q6_k_block(0x3c00, &[0u8; 128], &[0xffu8; 64], &sc);
    let out = dequantize_q6_k(&block).unwrap();
    let want: [f32; 16] = [
        16.0, 32.0, 48.0, 64.0, 80.0, 96.0, 112.0, 128.0, -16.0, -32.0, -48.0, -64.0, -128.0,
        128.0, 128.0, 128.0,
    ];
    for (block_idx, &w) in want.iter().enumerate() {
        assert_same(out[16 * block_idx], w, "scale index");
        assert_same(out[16 * block_idx + 15], w, "scale index end");
    }
    assert_same(out[127], 128.0, "end of first half");
    assert_same(out[128], -16.0, "first element of second half");
}

#[test]
fn q6_k_nibble_and_qh_bit_lanes() {
    // Lane 0: ql[0] = 0x0f, ql[32] = 0x03, qh[0] = 0xe4.
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    ql[0] = 0x0f;
    ql[32] = 0x03;
    qh[0] = 0xe4; // q1 upper 0, q2 upper 1, q3 upper 2, q4 upper 3
    let block = encode_q6_k_block(0x3c00, &ql, &qh, &[1; 16]);
    let out = dequantize_q6_k(&block).unwrap();
    // q1 = 15 -> -17, q2 = 3 | 0x10 = 19 -> -13, q3 = 0 | 0x20 = 32 -> 0,
    // q4 = 0 | 0x30 = 48 -> 16.
    assert_same(out[0], -17.0, "q1 low nibble");
    assert_same(out[32], -13.0, "q2 low nibble + qh bits 2..3");
    assert_same(out[64], 0.0, "q3 high nibble + qh bits 4..5");
    assert_same(out[96], 16.0, "q4 high nibble + qh bits 6..7");
    // Untouched lanes are q = 0, i.e. -32.
    assert_same(out[1], -32.0, "lane 1");
    assert_same(out[33], -32.0, "lane 1 q2");
    assert_same(out[127], -32.0, "end of first half");
    assert_same(out[128], -32.0, "second half");
    assert_same(out[255], -32.0, "second half end");
}

// -------------------------------------------------------- length validation

#[test]
fn misaligned_payload_lengths_are_rejected() {
    for len in [1usize, 143, 145, 287] {
        assert_eq!(
            dequantize_q4_k(&vec![0u8; len]).unwrap_err(),
            DequantError::BadBlockLength {
                len,
                block_bytes: Q4_K_BLOCK_BYTES
            }
        );
    }
    for len in [1usize, 209, 211, 419] {
        assert_eq!(
            dequantize_q6_k(&vec![0u8; len]).unwrap_err(),
            DequantError::BadBlockLength {
                len,
                block_bytes: Q6_K_BLOCK_BYTES
            }
        );
    }
    // The iterator constructors enforce the same rule.
    assert!(Q4KBlocks::new(&[0u8; 143]).is_err());
    assert!(Q6KBlocks::new(&[0u8; 211]).is_err());
}

#[test]
fn empty_payload_decodes_to_empty() {
    assert!(dequantize_q4_k(&[]).unwrap().is_empty());
    assert!(dequantize_q6_k(&[]).unwrap().is_empty());
    assert_eq!(Q4KBlocks::new(&[]).unwrap().len(), 0);
    assert_eq!(Q6KBlocks::new(&[]).unwrap().len(), 0);
}

#[test]
fn block_iterators_are_exact_and_zero_blocks_decode_to_zero() {
    let q4 = vec![0u8; Q4_K_BLOCK_BYTES * 3];
    let mut it = Q4KBlocks::new(&q4).unwrap();
    assert_eq!(it.len(), 3);
    for block in &mut it {
        assert_eq!(block.len(), QK_K);
        assert!(block.iter().all(|&v| v == 0.0));
    }
    assert_eq!(it.len(), 0);
    assert!(it.next().is_none());
    assert_eq!(Q4KBlocks::new(&q4).unwrap().flatten().count(), 3 * QK_K);

    let q6 = vec![0u8; Q6_K_BLOCK_BYTES * 2];
    let mut it = Q6KBlocks::new(&q6).unwrap();
    assert_eq!(it.len(), 2);
    assert_eq!(Q6KBlocks::new(&q6).unwrap().flatten().count(), 2 * QK_K);
    it.next();
    it.next();
    assert!(it.next().is_none());
}

// ---------------------------------------------------------- tensor shapes

#[test]
fn tensor_shape_validation() {
    let q4 = vec![0u8; Q4_K_BLOCK_BYTES];
    let q6 = vec![0u8; Q6_K_BLOCK_BYTES];

    // Valid shapes covering each rank.
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[256], &q4).unwrap().len(),
        QK_K
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[2, 128], &q4)
            .unwrap()
            .len(),
        QK_K
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[1, 1, 2, 128], &q4)
            .unwrap()
            .len(),
        QK_K
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q6K, &[256], &q6).unwrap().len(),
        QK_K
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q6K, &[2, 256], &vec![0u8; 2 * Q6_K_BLOCK_BYTES])
            .unwrap()
            .len(),
        2 * QK_K
    );

    // Shape rejected: not a whole block, zero dim, bad rank, overflow.
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[128], &q4).unwrap_err(),
        DequantError::NotBlockAligned {
            elements: 128,
            block: 256
        }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[0], &q4).unwrap_err(),
        DequantError::ZeroDimension { axis: 0 }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[], &q4).unwrap_err(),
        DequantError::InvalidRank { rank: 0 }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[1, 1, 1, 1, 1], &q4).unwrap_err(),
        DequantError::InvalidRank { rank: 5 }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[u64::MAX, 2], &q4).unwrap_err(),
        DequantError::Overflow {
            what: "tensor element count"
        }
    );

    // Extent must be exact: shorter, longer, or wrong block count.
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[256], &q4[..143]).unwrap_err(),
        DequantError::LengthMismatch {
            expected: 144,
            actual: 143
        }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[256], &vec![0u8; 288]).unwrap_err(),
        DequantError::LengthMismatch {
            expected: 144,
            actual: 288
        }
    );
    assert_eq!(
        dequantize_tensor(GgmlType::Q4K, &[512], &q4).unwrap_err(),
        DequantError::LengthMismatch {
            expected: 288,
            actual: 144
        }
    );

    // Unsupported type is rejected before the extent check.
    assert_eq!(
        dequantize_tensor(GgmlType::Iq1S, &[256], &q4).unwrap_err(),
        DequantError::UnsupportedType(GgmlType::Iq1S)
    );
}

#[test]
fn tensor_decode_matches_raw_payload_decode() {
    let mut rng = Rng::new(0x007e_57ed);
    let payload: Vec<u8> = (0..2 * Q4_K_BLOCK_BYTES).map(|_| rng.byte()).collect();
    let raw = dequantize_q4_k(&payload).unwrap();
    let shaped = dequantize_tensor(GgmlType::Q4K, &[2, 256], &payload).unwrap();
    assert_same_bits(&raw, &shaped);

    let payload: Vec<u8> = (0..3 * Q6_K_BLOCK_BYTES).map(|_| rng.byte()).collect();
    let raw = dequantize_q6_k(&payload).unwrap();
    let shaped = dequantize_tensor(GgmlType::Q6K, &[256, 3], &payload).unwrap();
    assert_same_bits(&raw, &shaped);
}

#[test]
fn q8_0_q5_k_iq4_nl_iq4_xs_bf16_dequant_exact() {
    use tachyon_formats::{
        IQ4_NL_BLOCK_BYTES, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, Q5_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
        bf16_to_f32, dequantize_iq4_nl, dequantize_iq4_xs, dequantize_q5_k, dequantize_q8_0,
        dequantize_row_into,
    };

    // Q8_0: d=0.5 (0x3800), qs=[0, 1, -1, 127, -128, ...]
    let mut q8 = vec![0u8; Q8_0_BLOCK_BYTES];
    q8[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    q8[2] = 0;
    q8[3] = 1;
    q8[4] = (-1i8) as u8;
    q8[5] = 127i8 as u8;
    q8[6] = (-128i8) as u8;
    let out = dequantize_q8_0(&q8).unwrap();
    assert_eq!(out.len(), 32);
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 0.5);
    assert_eq!(out[2], -0.5);
    assert_eq!(out[3], 63.5);
    assert_eq!(out[4], -64.0);

    // IQ4_NL: d=1.0 (0x3c00), qs[j]=0xF0 -> low=0 (-127), high=15 (113)
    let mut iq4nl = vec![0u8; IQ4_NL_BLOCK_BYTES];
    iq4nl[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for b in &mut iq4nl[2..18] {
        *b = 0xf0;
    }
    let out = dequantize_iq4_nl(&iq4nl).unwrap();
    assert_eq!(out.len(), 32);
    assert_eq!(out[0], f32::from(KVALUES_IQ4NL[0]));
    assert_eq!(out[16], f32::from(KVALUES_IQ4NL[15]));

    // Q5_K: d=1.0, dmin=0.5, sc=[2;8], m=[1;8], qh[0]=3 (high bit set for lo0 & hi0), qs[0]=0x43
    let mut q5 = vec![0u8; Q5_K_BLOCK_BYTES];
    q5[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    q5[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    q5[4..16].copy_from_slice(&pack_q4_k_scales(&[2; 8], &[1; 8]));
    q5[16] = 0b0000_0011;
    q5[48] = 0x43; // lo=3+16=19, hi=4+16=20
    let out = dequantize_q5_k(&q5).unwrap();
    assert_eq!(out[0], 2.0 * 19.0 - 0.5);
    assert_eq!(out[32], 2.0 * 20.0 - 0.5);
    assert_eq!(out[1], -0.5);

    // IQ4_XS: d=0.5 (0x3800), ls for ib=0 is 34 (dl = 0.5*(34-32) = 1.0), ib=7 is 30 (dl = -1.0)
    // ls[0] = 34 = 0x22 -> scales_l[0] low nibble = 2, scales_h bits 0..1 = 2
    // ls[7] = 30 = 0x1e -> scales_l[3] high nibble = 14, scales_h bits 14..15 = 1
    let mut iq4xs = vec![0u8; IQ4_XS_BLOCK_BYTES];
    iq4xs[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    let scales_h: u16 = 2 | (1 << 14);
    iq4xs[2..4].copy_from_slice(&scales_h.to_le_bytes());
    iq4xs[4] = 0x02;
    iq4xs[7] = 0xe0;
    iq4xs[8] = 0x80; // ib=0, j=0: lo=0 (-127), hi=8 (+1)
    iq4xs[8 + 7 * 16] = 0x80; // ib=7, j=0
    let out = dequantize_iq4_xs(&iq4xs).unwrap();
    assert_eq!(out[0], -127.0);
    assert_eq!(out[16], 1.0);
    assert_eq!(out[7 * 32], 127.0);
    assert_eq!(out[7 * 32 + 16], -1.0);

    // BF16 & dequantize_row_into
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xc000), -2.0);
    let mut row = vec![0.0f32; 256];
    dequantize_row_into(GgmlType::Iq4Xs, &iq4xs, &mut row).unwrap();
    assert_same_bits(&out, &row);
}

/// Random payloads can contain NaN/Inf halves, so compare raw bits.
fn assert_same_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (idx, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "element {idx}");
    }
}

// -------------------------------------------------------------- properties

#[test]
fn arbitrary_block_bytes_never_panic_and_fill_exactly() {
    let mut rng = Rng::new(0xdead_beef);
    for _ in 0..64 {
        let q4: Vec<u8> = (0..Q4_K_BLOCK_BYTES).map(|_| rng.byte()).collect();
        assert_eq!(dequantize_q4_k(&q4).unwrap().len(), QK_K);
        let q6: Vec<u8> = (0..Q6_K_BLOCK_BYTES).map(|_| rng.byte()).collect();
        assert_eq!(dequantize_q6_k(&q6).unwrap().len(), QK_K);
    }
}

#[test]
fn random_q4_k_blocks_round_trip() {
    let mut rng = Rng::new(0x4b51_2024);
    for case in 0..256 {
        let d_bits = rng.finite_f16();
        let dmin_bits = rng.finite_f16();
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = rng.below(64) as u8;
            m[j] = rng.below(64) as u8;
        }
        let mut qs = [0u8; 128];
        for byte in &mut qs {
            *byte = rng.byte();
        }
        let block = encode_q4_k_block(d_bits, dmin_bits, &sc, &m, &qs);
        let out = dequantize_q4_k(&block).unwrap();
        assert_eq!(out.len(), QK_K);

        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        for group in 0..4 {
            let d_lo = d * f32::from(sc[2 * group]);
            let b_lo = dmin * f32::from(m[2 * group]);
            let d_hi = d * f32::from(sc[2 * group + 1]);
            let b_hi = dmin * f32::from(m[2 * group + 1]);
            for l in 0..32 {
                let byte = qs[32 * group + l];
                let want_lo = d_lo * f32::from(byte & 0x0f) - b_lo;
                let want_hi = d_hi * f32::from(byte >> 4) - b_hi;
                assert_same(
                    out[64 * group + l],
                    want_lo,
                    &format!("case {case} group {group} lane {l} low"),
                );
                assert_same(
                    out[64 * group + 32 + l],
                    want_hi,
                    &format!("case {case} group {group} lane {l} high"),
                );
            }
        }
    }
}

#[test]
fn random_q6_k_blocks_round_trip() {
    let mut rng = Rng::new(0x004b_516b);
    for case in 0..256 {
        let d_bits = rng.finite_f16();
        let mut sc = [0i8; 16];
        for s in &mut sc {
            *s = rng.byte() as i8;
        }
        let mut q = [0u8; 256];
        for v in &mut q {
            *v = rng.below(64) as u8;
        }
        let (ql, qh) = pack_q6_k_quants(&q);
        let block = encode_q6_k_block(d_bits, &ql, &qh, &sc);
        let out = dequantize_q6_k(&block).unwrap();
        assert_eq!(out.len(), QK_K);

        let d = f16_to_f32(d_bits);
        for half in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                for (k, lane) in [0usize, 2, 4, 6].into_iter().enumerate() {
                    let idx = 128 * half + l + 32 * k;
                    let want =
                        d * f32::from(sc[8 * half + is + lane]) * f32::from(q[idx] as i16 - 32);
                    assert_same(
                        out[idx],
                        want,
                        &format!("case {case} half {half} lane {l} q{k}"),
                    );
                }
            }
        }
    }
}
