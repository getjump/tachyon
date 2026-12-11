//! Small helpers over the `tachyon_mlx` surface, kept 1:1 with the reference's
//! `mx` calls so the graph is op-for-op the same.

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

pub type R<T> = Result<T, Error>;

pub fn shape_i64(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

pub fn dtype_of(a: &MlxArray) -> R<DType> {
    match a.dtype().as_str() {
        "bfloat16" => Ok(DType::BF16),
        "float16" => Ok(DType::F16),
        "float32" => Ok(DType::F32),
        "int32" => Ok(DType::I32),
        "uint32" => Ok(DType::U32),
        other => Err(Error::Mlx(format!("unsupported array dtype {other}"))),
    }
}

pub fn reshape(a: &MlxArray, shape: &[usize]) -> R<MlxArray> {
    a.reshape(&shape_i64(shape))
}

/// `a` in `dtype`: a refcounted clone when it already has it, else `astype`.
pub fn to_dtype(a: &MlxArray, dtype: DType) -> R<MlxArray> {
    if dtype_of(a)? == dtype {
        a.try_clone()
    } else {
        a.astype(dtype)
    }
}

/// `mx.softplus(x)` = `mx.logaddexp(x, 0)`, in the input dtype.
///
/// MLX's Metal `logaddexp` is not an f32 op that rounds once: it is
/// `max(x,0) + log1p(exp(min(x,0) - max(x,0)))` evaluated **in the array's
/// dtype** (`backend/metal/kernels/binary_ops.h`), where the bf16 `log1p` is
/// `T(x * (log(1 + x) / ((1 + x) - 1)))` with the two sums in f32 and the
/// result rounded to bf16 (`backend/metal/kernels/utils.h`). Computing it in
/// f32 and rounding once is 1 bf16 ulp off, which `exp(-exp(A_log) * ·)`
/// turns into the measured 0.007812 GDN drift. The ops below replay that
/// exact sequence, so `softplus` matches `mx.logaddexp` bit for bit in both
/// bf16 and f32.
pub fn softplus(x: &MlxArray) -> R<MlxArray> {
    let dtype = dtype_of(x)?;
    let hi = x.maximum_scalar(0.0)?;
    let lo = x.minimum_scalar(0.0)?;
    // `exp(min - max)`; both operands are exact, so the difference is too.
    let e = lo.subtract(&hi)?.exp()?;
    // bf16 `log1p(e)`: `1 + e` and `log` in f32, only the product rounded.
    let ef = e.astype(DType::F32)?;
    let xp1 = ef.add_scalar(1.0)?;
    let denom = xp1.subtract_scalar(1.0)?;
    let t = ef.multiply(&xp1.log()?.divide(&denom)?)?.astype(dtype)?;
    // `1 + e == 1`: the reference returns `e` itself.
    let floored = denom.equal_scalar(0.0)?;
    let t = tachyon_mlx::where_select(&floored, &e, &t)?;
    hi.add(&t)
}

/// `mx.tile(x, (1, 1, times))`: `times` copies of `x` along a new trailing axis,
/// flattened into the last dimension.
pub fn tile_last(x: &MlxArray, b: usize, s: usize, d: usize, times: usize) -> R<MlxArray> {
    let xr = reshape(x, &[b, s, 1, d])?;
    let copies = MlxArray::zeros(&[b, s, times, d], dtype_of(x)?)?;
    let tiled = xr.add(&copies)?;
    reshape(&tiled, &[b, s, d * times])
}

/// `mx.repeat(x, times, axis=-2)` on `[b, s, heads, d]`, i.e. each head repeated
/// `times` in place, through a broadcast add of zeros.
pub fn repeat_heads(
    x: &MlxArray,
    b: usize,
    s: usize,
    heads: usize,
    d: usize,
    times: usize,
) -> R<MlxArray> {
    let xr = reshape(x, &[b, s, heads, 1, d])?;
    let zeros = MlxArray::zeros(&[b, s, heads, times, d], dtype_of(x)?)?;
    let wide = xr.add(&zeros)?;
    reshape(&wide, &[b, s, heads * times, d])
}

/// Veltkamp split constant, `2**12 + 1`: `x = hi + lo` exactly, each half 12 bits.
const SPLIT: f32 = 4097.0;

fn split(x: &MlxArray) -> R<(MlxArray, MlxArray)> {
    let c = x.multiply_scalar(SPLIT)?;
    let hi = c.subtract(&c.subtract(x)?)?;
    let lo = x.subtract(&hi)?;
    Ok((hi, lo))
}

/// `fma(a, b, c)` = `fl(a*b + c)` with a single rounding.
///
/// The reference's GDN Metal kernel (`kernels/gated_delta.py`) contracts
/// `acc += state[i] * k[i]`, `state[i] += k[i] * delta` and
/// `out += state[i] * q[i]` into fused multiply-adds, and Metal's
/// `-ffast-math` makes that contraction exact. Eager MLX ops cannot contract,
/// so `a*b` then `+ c` rounds twice and lands 1 f32 ulp away, which then leaks
/// through the bf16 output of the recurrence. This replays the contraction
/// with f32 ops: Dekker's exact product (TwoProd) plus the TwoSum error term,
/// then one final add.
pub fn fma32(a: &MlxArray, b: &MlxArray, c: &MlxArray) -> R<MlxArray> {
    let p = a.multiply(b)?;
    let (ah, al) = split(a)?;
    let (bh, bl) = split(b)?;
    let e = ah
        .multiply(&bh)?
        .subtract(&p)?
        .add(&ah.multiply(&bl)?)?
        .add(&al.multiply(&bh)?)?
        .add(&al.multiply(&bl)?)?;
    let s = p.add(c)?;
    let bb = s.subtract(&p)?;
    let err = p.subtract(&s.subtract(&bb)?)?.add(&c.subtract(&bb)?)?;
    s.add(&e.add(&err)?)
}

/// Reshape the last axis `n` into `[n / inner, inner]`.
fn split_last(x: &MlxArray, inner: usize) -> R<MlxArray> {
    let shape = x.shape();
    let n = *shape
        .last()
        .ok_or_else(|| Error::Mlx("split_last on a scalar".into()))?;
    let mut out = shape[..shape.len() - 1].to_vec();
    out.push(n / inner);
    out.push(inner);
    reshape(x, &out)
}

/// Element `i` of the last axis of `[..., n]`, dropping that axis.
fn nth_last(x: &MlxArray, i: usize) -> R<MlxArray> {
    let shape = x.shape();
    let last = shape.len() - 1;
    let mut start = vec![0i32; shape.len()];
    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    start[last] = i as i32;
    stop[last] = i as i32 + 1;
    let strides = vec![1i32; shape.len()];
    let part = x.slice(&start, &stop, &strides)?;
    reshape(&part, &shape[..last])
}

/// Balanced pairwise sum of a power-of-two last axis: adjacent elements pair,
/// then the halves pair, as the kernel's ascending butterfly does.
fn pairwise_last(x: &MlxArray) -> R<MlxArray> {
    let mut cur = x.try_clone()?;
    loop {
        let shape = cur.shape();
        let last = shape.len() - 1;
        let n = shape[last];
        if n == 1 {
            return reshape(&cur, &shape[..last]);
        }
        if n % 2 != 0 {
            return Err(Error::InvalidConfig(format!(
                "pairwise sum needs a power-of-two axis, got {n}"
            )));
        }
        let half = n / 2;
        let mut paired = shape[..last].to_vec();
        paired.push(half);
        paired.push(2);
        let parts = reshape(&cur, &paired)?.split_at(&[1], (last + 1) as i32)?;
        let mut summed = shape[..last].to_vec();
        summed.push(half);
        cur = reshape(&parts[0].add(&parts[1])?, &summed)?;
    }
}

/// `sum(rows * k, axis=-1)` exactly as the reference's f32 GDN kernel does it:
/// 32 contiguous 4-element chains (`acc = fma(x, y, acc)`), then a balanced
/// pairwise tree over the 32 partials. `rows` broadcasts against `k`.
pub fn fma_dot(rows: &MlxArray, k: &MlxArray) -> R<MlxArray> {
    let n = *rows
        .shape()
        .last()
        .ok_or_else(|| Error::Mlx("fma_dot on a scalar".into()))?;
    if n % 4 != 0 || !(n / 4).is_power_of_two() {
        return Err(Error::InvalidConfig(format!(
            "fma_dot needs 4-element groups and a power-of-two group count, got {n}"
        )));
    }
    let x = split_last(rows, 4)?;
    let y = split_last(k, 4)?;
    let shape = x.shape();
    let mut acc = MlxArray::zeros(&shape[..shape.len() - 1], DType::F32)?;
    for i in 0..4 {
        acc = fma32(&nth_last(&x, i)?, &nth_last(&y, i)?, &acc)?;
    }
    pairwise_last(&acc)
}
