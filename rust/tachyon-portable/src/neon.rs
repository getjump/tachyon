//! `neon-i8`: 4-bit weights times int8 activations on aarch64 with the
//! dot-product instructions (`SDOT`, `dotprod`).
//!
//! Each input row is quantized once per linear in blocks of 32, in two int8
//! levels: `x ~ u * (254 * hi + lo)` with one f32 unit `u` per block, `hi` the
//! block rounded to int8 and `lo` its rounding error in steps of 1/254 of
//! that. The two levels carry about 15 bits, finer than bf16. A weight row's
//! 4-bit values are multiplied with both levels in 32-bit integer lanes, and
//! every block's integer sum is scaled back to f32 with the weight group's
//! scale and the block's unit. The affine bias term uses the exact f32 sum of
//! the input group. Linears this path does not cover (dense, other bit
//! widths) run the reference.

use std::arch::aarch64::*;

use tachyon_core::{DType, Error};

use crate::kernels::{Kernels, Linear, LinearJob, QuantWeights, Weights};
use crate::reference;
use crate::weights::f16_to_f32;

/// Steps of the low level per step of the high one.
const LO: i32 = 254;

/// Values per int8 block: two 16-byte vectors, one of the even and one of
/// the odd inputs, matching the low and high nibbles of 16 weight bytes.
const BLOCK: usize = 32;

pub struct NeonI8;

impl NeonI8 {
    pub fn new() -> Result<Self, Error> {
        if supported() {
            Ok(Self)
        } else {
            Err(Error::InvalidConfig(
                "kernel set neon-i8 needs an aarch64 CPU with the dot-product \
                 instructions (dotprod), and this one has none"
                    .into(),
            ))
        }
    }
}

/// Whether this CPU runs the set.
pub fn supported() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

/// An input to one linear, ready for [`q4_q8_dot`].
enum Input {
    Int8 {
        /// `[rows, cols]` each, every block of 32 as its 16 even then 16 odd
        /// values: the high level and the low level.
        hi: Vec<i8>,
        lo: Vec<i8>,
        /// `[rows, cols / 32]`: the unit of `254 * hi + lo`.
        unit: Vec<f32>,
        /// `[rows, cols / group]`: exact f32 sums of the input groups.
        sum: Vec<f32>,
    },
    Reference(Option<Vec<f32>>),
}

fn covered(w: &Linear) -> Option<&QuantWeights> {
    match &w.weights {
        Weights::Quantized(q)
            if q.bits == 4
                && q.group.is_multiple_of(BLOCK)
                && w.cols.is_multiple_of(q.group)
                && matches!(q.scales.dtype, DType::BF16 | DType::F16 | DType::F32)
                && q.scales.dtype == q.biases.dtype =>
        {
            Some(q)
        }
        _ => None,
    }
}

fn prepare_input(w: &Linear, x: &[f32], rows: usize) -> Input {
    let Some(q) = covered(w) else {
        let sums = match &w.weights {
            Weights::Quantized(q) if rows == 1 && q.bits == 4 && q.group.is_multiple_of(8) => {
                Some(x.chunks_exact(q.group).map(|g| g.iter().sum()).collect())
            }
            _ => None,
        };
        return Input::Reference(sums);
    };
    let k = w.cols;
    let mut hi = vec![0i8; rows * k];
    let mut lo = vec![0i8; rows * k];
    let mut unit = vec![0f32; rows * k / BLOCK];
    for (((xb, hb), lb), u) in x
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(hi.as_chunks_mut::<BLOCK>().0)
        .zip(lo.as_chunks_mut::<BLOCK>().0)
        .zip(unit.iter_mut())
    {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let step = amax / 127.0;
        let (inv, inv_lo) = (127.0 / amax, LO as f32 / step);
        *u = step / LO as f32;
        for (j, &v) in xb.iter().enumerate() {
            let h = (v * inv).round();
            let l = ((v - h * step) * inv_lo).round().clamp(-127.0, 127.0);
            let at = if j % 2 == 0 { j / 2 } else { BLOCK / 2 + j / 2 };
            hb[at] = h as i8;
            lb[at] = l as i8;
        }
    }
    let sum = x.chunks_exact(q.group).map(|g| g.iter().sum()).collect();
    Input::Int8 { hi, lo, unit, sum }
}

fn fill(w: &Linear, x: &[f32], rows: usize, input: &Input, first: usize, out: &mut [f32]) {
    let (q, hi, lo, unit, gs) = match (covered(w), input) {
        (Some(q), Input::Int8 { hi, lo, unit, sum }) => (q, hi, lo, unit, sum),
        (_, Input::Reference(sums)) => {
            return reference::weight_rows(w, x, rows, sums.as_deref(), first, out);
        }
        _ => unreachable!("input prepared for another weight layout"),
    };
    let k = w.cols;
    let groups = k / q.group;
    let row_bytes = k / 2;
    let packed = q.packed.as_slice();
    let (sd, bd) = (q.scales.bytes.as_slice(), q.biases.bytes.as_slice());
    let mut s = vec![0f32; groups];
    let mut b = vec![0f32; groups];
    for (i, o) in out.chunks_mut(rows).enumerate() {
        let n = first + i;
        floats(q.scales.dtype, sd, n * groups, &mut s);
        floats(q.biases.dtype, bd, n * groups, &mut b);
        let wrow = &packed[n * row_bytes..(n + 1) * row_bytes];
        for (r, v) in o.iter_mut().enumerate() {
            let x = Q8 {
                hi: &hi[r * k..(r + 1) * k],
                lo: &lo[r * k..(r + 1) * k],
                unit: &unit[r * k / BLOCK..(r + 1) * k / BLOCK],
                sum: &gs[r * groups..(r + 1) * groups],
            };
            // SAFETY: `NeonI8::new` checked `dotprod`.
            *v = unsafe { q4_q8_dot(wrow, &s, &b, q.group, &x) };
        }
    }
}

/// One quantized input row: `hi`, `lo: [cols]`, `unit: [cols / 32]`,
/// `sum: [cols / group]`.
struct Q8<'a> {
    hi: &'a [i8],
    lo: &'a [i8],
    unit: &'a [f32],
    sum: &'a [f32],
}

/// `out.len()` floats of `raw` from element `start`, with the dtype matched
/// once per call rather than per value.
#[inline]
fn floats(dtype: DType, raw: &[u8], start: usize, out: &mut [f32]) {
    match dtype {
        DType::BF16 => {
            let raw = &raw[2 * start..2 * (start + out.len())];
            for (o, h) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*h) as u32) << 16);
            }
        }
        DType::F16 => {
            let raw = &raw[2 * start..2 * (start + out.len())];
            for (o, h) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f16_to_f32(u16::from_le_bytes(*h));
            }
        }
        DType::F32 => {
            let raw = &raw[4 * start..4 * (start + out.len())];
            for (o, f) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*f);
            }
        }
        DType::I8 | DType::I32 | DType::U32 => unreachable!("scales hold only float dtypes"),
    }
}

/// One output, `sum_g (s[g] * dot_g + b[g] * sum[g])`, where `dot_g` sums
/// `unit[blk] * (q . (254 * hi + lo))` over the blocks of group `g`; `w:
/// [cols / 2]` holds the packed 4-bit values `q`, and `s`, `b: [cols / group]`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_q8_dot(w: &[u8], s: &[f32], b: &[f32], group: usize, x: &Q8<'_>) -> f32 {
    let blocks = x.unit.len();
    assert!(
        w.len() == blocks * BLOCK / 2
            && x.hi.len() == blocks * BLOCK
            && x.lo.len() == blocks * BLOCK
            && s.len() * group == blocks * BLOCK
            && b.len() == s.len()
            && x.sum.len() == s.len()
    );
    let per_group = group / BLOCK;
    let mask = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    let mut bias = 0f32;
    for g in 0..s.len() {
        bias += b[g] * x.sum[g];
        for blk in g * per_group..(g + 1) * per_group {
            // SAFETY: `blk < blocks`, so the 16 weight bytes and the 32 bytes
            // of each level are in bounds (asserted above).
            let (v, he, ho, le, lo) = unsafe {
                let at = blk * BLOCK;
                (
                    vld1q_u8(w.as_ptr().add(at / 2)),
                    vld1q_s8(x.hi.as_ptr().add(at)),
                    vld1q_s8(x.hi.as_ptr().add(at + BLOCK / 2)),
                    vld1q_s8(x.lo.as_ptr().add(at)),
                    vld1q_s8(x.lo.as_ptr().add(at + BLOCK / 2)),
                )
            };
            let even = vreinterpretq_s8_u8(vandq_u8(v, mask));
            let odd = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
            let high = vdotq_s32(vdotq_s32(zero, even, he), odd, ho);
            let low = vdotq_s32(vdotq_s32(zero, even, le), odd, lo);
            let p = vmlaq_n_s32(low, high, LO);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), s[g] * x.unit[blk]);
        }
    }
    vaddvq_f32(acc) + bias
}

impl Kernels for NeonI8 {
    fn name(&self) -> &str {
        "neon-i8"
    }

    fn device(&self) -> String {
        format!(
            "host, {} threads, int8 dot product",
            rayon::current_num_threads()
        )
    }

    fn linear(&self, w: &Linear, x: &[f32], rows: usize, y: &mut [f32]) -> Result<(), Error> {
        self.linears(&mut [LinearJob { w, x, rows, y }])
    }

    fn linears(&self, jobs: &mut [LinearJob<'_>]) -> Result<(), Error> {
        reference::schedule(jobs, prepare_input, fill);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{Bytes, Floats};

    /// Group 32 with f32 scales and biases, the layout of a converted
    /// `Q4_K` checkpoint, against the reference kernel.
    #[test]
    fn matches_the_reference_on_group_32_f32_scales() {
        if !supported() {
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let unit = |v: u64| (v >> 40) as f32 / (1u64 << 24) as f32;
        let (rows, cols) = (40, 224);
        let groups = rows * cols / 32;
        let packed = Bytes::owned(rows * cols / 2, |o| {
            o.iter_mut().for_each(|b| *b = rnd() as u8)
        })
        .unwrap();
        let scales: Vec<f32> = (0..groups).map(|_| 0.01 + 0.03 * unit(rnd())).collect();
        let biases: Vec<f32> = scales
            .iter()
            .map(|s| -8.0 * s + 0.01 * unit(rnd()))
            .collect();
        let w = Linear {
            id: 0,
            rows,
            cols,
            weights: Weights::Quantized(QuantWeights {
                bits: 4,
                group: 32,
                packed,
                scales: Floats::from_f32(&scales).unwrap(),
                biases: Floats::from_f32(&biases).unwrap(),
            }),
        };
        let neon = NeonI8::new().unwrap();
        for n in [1, 4] {
            let x: Vec<f32> = (0..n * cols).map(|_| 4.0 * unit(rnd()) - 2.0).collect();
            let (mut a, mut b) = (vec![0f32; n * rows], vec![0f32; n * rows]);
            reference::linear(&w, &x, n, &mut a);
            neon.linear(&w, &x, n, &mut b).unwrap();
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = a
                .iter()
                .zip(&b)
                .fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(diff <= 1e-3 * scale, "{n} rows: {diff} of {scale}");
        }
    }
}
