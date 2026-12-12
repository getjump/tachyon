//! Golden parity for the Qwen4 graph ops.
//!
//! Python (MLX, Apple GPU) generated every `const` below with the same
//! integer-derived f32 inputs the tests rebuild, so the two sides see bit-equal
//! inputs and only the bridge path can differ.
//!
//! Goldens were produced with:
//!   x = mx.array([((i*37+11) % 23 - 11) / 8.0 for i in range(24)], mx.float32)
//!   ... see each test for its formula; `mx.fast.rms_norm`, `mx.fast.rope`,
//!   `mx.fast.scaled_dot_product_attention`, `mx.softmax`,
//!   `mx.take_along_axis`, `mx.conv1d`, `mx.matmul`, `mx.cumsum`, `mx.take`.

use tachyon_core::DType;
use tachyon_mlx::{MlxArray, concatenate, eval, where_select};

fn matrix(shape: &[usize], f: impl Fn(usize) -> f32) -> MlxArray {
    let n: usize = shape.iter().product();
    let values: Vec<f32> = (0..n).map(f).collect();
    MlxArray::from_f32(shape, &values).unwrap()
}

fn assert_close(got: &MlxArray, want: &[f32], tol: f32, label: &str) {
    eval(std::slice::from_ref(got)).unwrap();
    let values = got.to_vec_f32().unwrap();
    assert_eq!(values.len(), want.len(), "{label}: element count");
    let mut worst = (0.0_f32, 0usize);
    for (i, (got, want)) in values.iter().zip(want).enumerate() {
        let error = (got - want).abs();
        if error > worst.0 {
            worst = (error, i);
        }
    }
    println!(
        "{label}: max abs error {:e} at {} (got {} want {})",
        worst.0, worst.1, values[worst.1], want[worst.1]
    );
    assert!(
        worst.0 <= tol,
        "{label}: max abs error {:e} > {tol:e}",
        worst.0
    );
}

const RMS_NORM: [f32; 24] = [
    0.0,
    -1.425_936_5,
    0.905_356_47,
    -0.814_820_8,
    1.058_017_7,
    0.123_435_39,
    -1.1285522,
    0.952_215_9,
    -0.33264935,
    1.423,
    0.295_688_3,
    -1.164_272_7,
    0.776_181_76,
    -0.258_727_25,
    -1.626_285_7,
    0.498_974_03,
    -0.634_810_6,
    0.987_483_14,
    -0.141_069_02,
    -1.5870266,
    0.543_213_9,
    -0.792_186_9,
    1.629_641_7,
    0.0,
];

const ROPE: [f32; 48] = [
    0.159_298_12,
    -0.995_800_6,
    -0.654_025_3,
    -0.154_939_26,
    -0.875,
    0.75,
    0.0,
    -0.75,
    -1.044_939_8,
    0.084_910_66,
    -0.253_674_92,
    1.004_198_7,
    0.25,
    -0.5,
    1.125,
    0.375,
    0.373_088_84,
    -1.111_099_4,
    0.501_427_7,
    -0.305_914_16,
    -1.0,
    0.625,
    -0.125,
    -0.875,
    -0.636_654_4,
    -0.026_246_065,
    0.848_334_4,
    0.874_606_3,
    0.125,
    -0.625,
    1.0,
    0.25,
    0.610_622_76,
    1.139_096,
    0.133_284_9,
    -0.329_712,
    -1.125,
    0.5,
    -0.25,
    -1.0,
    -0.661_769_9,
    -0.162_328_18,
    -0.847_532_15,
    0.742_815_4,
    0.0,
    -0.75,
    0.875,
    0.125,
];

const SDPA: [f32; 24] = [
    0.008_149_579,
    0.133_149_56,
    -0.231_252_3,
    -0.106_252_3,
    -0.117734335,
    0.007_265_672,
    -0.151_933_45,
    -0.026_933_44,
    -0.079_223_484,
    0.045_776_53,
    -0.093_448_61,
    0.031_551_395,
    0.106_803_27,
    -0.115_792_7,
    0.009_207_308,
    0.134_207_31,
    0.084_778_9,
    -0.19544448,
    -0.070_444_47,
    0.054_555_52,
    -0.016_201_202,
    -0.177_696_53,
    -0.052_696_545,
    0.072_303_45,
];

const SOFTMAX: [f32; 10] = [
    0.199_535_33,
    0.094_253_816,
    0.25620842,
    0.121_024_29,
    0.328_978_12,
    0.137_787_37,
    0.374_544_9,
    0.176_922_49,
    0.083_572_27,
    0.227_172_96,
];

const TAKE_ALONG: [f32; 6] = [0.0, 0.25, 0.75, 0.25, 0.5, 1.0];

const CONV1D: [f32; 16] = [
    0.046875, 0.109375, -0.015625, -0.203125, 0.078125, 0.078125, 0.0, 0.171875, 0.109375,
    0.046875, 0.015625, 0.265625, 0.140625, 0.015625, 0.03125, 0.078125,
];

const MATMUL: [f32; 8] = [
    0.546875, -0.203125, 0.59375, -0.15625, -0.203125, 0.078125, -0.15625, 0.125,
];

const CUMSUM: [f32; 8] = [-0.25, 0.125, 0.25, 0.125, -0.375, -0.125, -0.125, -0.375];

const EMBED: [f32; 12] = [
    -0.375, 0.0, 0.375, -0.25, 0.125, -0.375, 0.25, -0.25, 0.125, 0.0, 0.375, -0.125,
];

#[test]
fn rms_norm_matches_python() {
    let x = matrix(&[2, 3, 4], |i| (((i * 37 + 11) % 23) as f32 - 11.0) / 8.0);
    let w = matrix(&[4], |j| 1.0 + (j as f32 - 2.0) / 8.0);
    let y = x.rms_norm(Some(&w), 1e-6).unwrap();
    assert_eq!(y.shape(), vec![2, 3, 4]);
    assert_close(&y, &RMS_NORM, 1e-4, "rms_norm");
}

#[test]
fn rope_matches_python() {
    let x = matrix(&[1, 2, 3, 8], |i| (((i * 13 + 7) % 19) as f32 - 9.0) / 8.0);
    let y = x.rope(4, false, Some(10000.0), 1.0, 3).unwrap();
    assert_eq!(y.shape(), vec![1, 2, 3, 8]);
    assert_close(&y, &ROPE, 1e-4, "rope");
}

#[test]
fn sdpa_matches_python() {
    let q = matrix(&[1, 2, 3, 4], |i| (((i * 17 + 5) % 13) as f32 - 6.0) / 8.0);
    let k = matrix(&[1, 2, 5, 4], |i| (((i * 19 + 3) % 17) as f32 - 8.0) / 8.0);
    let v = matrix(&[1, 2, 5, 4], |i| (((i * 23 + 1) % 11) as f32 - 5.0) / 8.0);
    let mut mask = Vec::with_capacity(2 * 3 * 5);
    for _b in 0..1 {
        for _h in 0..2 {
            for i in 0..3 {
                for j in 0..5 {
                    mask.push(j <= i + 2);
                }
            }
        }
    }
    let mask = MlxArray::from_bool(&[1, 2, 3, 5], &mask).unwrap();
    let y = q
        .scaled_dot_product_attention(&k, &v, 0.5, Some(&mask), "")
        .unwrap();
    assert_eq!(y.shape(), vec![1, 2, 3, 4]);
    assert_close(&y, &SDPA, 1e-4, "sdpa");
}

#[test]
fn softmax_matches_python() {
    let x = matrix(&[2, 5], |i| (((i * 11 + 3) % 7) as f32 - 3.0) / 4.0);
    let y = x.softmax(-1).unwrap();
    assert_eq!(y.shape(), vec![2, 5]);
    assert_close(&y, &SOFTMAX, 1e-4, "softmax");
}

#[test]
fn take_along_axis_matches_python() {
    let x = matrix(&[2, 4], |i| ((i * 9 + 1) % 5) as f32 / 4.0);
    let ids: Vec<f32> = (0..6).map(|i| (((i % 3) * 3 + 1) % 4) as f32).collect();
    let ids = MlxArray::from_f32(&[2, 3], &ids)
        .unwrap()
        .astype(DType::I32)
        .unwrap();
    let y = x.take_along_axis(&ids, -1).unwrap();
    assert_eq!(y.shape(), vec![2, 3]);
    assert_close(&y, &TAKE_ALONG, 1e-4, "take_along_axis");
}

#[test]
fn conv1d_matches_python() {
    let x = matrix(&[1, 6, 4], |i| (((i * 7 + 3) % 9) as f32 - 4.0) / 8.0);
    let w = matrix(&[4, 3, 1], |i| (((i * 5 + 1) % 7) as f32 - 3.0) / 8.0);
    let y = x.conv1d(&w, 1, 0, 1, 4).unwrap();
    assert_eq!(y.shape(), vec![1, 4, 4]);
    assert_close(&y, &CONV1D, 1e-4, "conv1d");
}

#[test]
fn matmul_matches_python() {
    let a = matrix(&[2, 3], |i| (((i * 7 + 2) % 9) as f32 - 4.0) / 8.0);
    let b = matrix(&[3, 4], |i| (((i * 5 + 3) % 11) as f32 - 5.0) / 8.0);
    let y = a.matmul(&b).unwrap();
    assert_eq!(y.shape(), vec![2, 4]);
    assert_close(&y, &MATMUL, 1e-4, "matmul");
}

#[test]
fn graph_ops_match_python() {
    let x = matrix(&[2, 4], |i| (((i * 5 + 1) % 7) as f32 - 3.0) / 8.0);

    // where(x > 0, x * 2 + 1, -x * 3).sum(axis=1, keepdims=True)
    let positive = x.greater_scalar(0.0).unwrap();
    let scaled = x.multiply_scalar(2.0).unwrap().add_scalar(1.0).unwrap();
    let negated = x
        .multiply_scalar(-1.0)
        .unwrap()
        .multiply_scalar(3.0)
        .unwrap();
    let picked = where_select(&positive, &scaled, &negated).unwrap();
    let summed = picked.sum(&[1], true).unwrap();
    assert_eq!(summed.shape(), vec![2, 1]);
    assert_close(&summed, &[4.125, 3.375], 1e-4, "where+sum");

    let cumsum = x.cumsum(1, false, true).unwrap();
    assert_eq!(cumsum.shape(), vec![2, 4]);
    assert_close(&cumsum, &CUMSUM, 1e-4, "cumsum");

    let table = matrix(&[4, 3], |i| (((i * 3 + 1) % 7) as f32 - 3.0) / 8.0);
    let ids = MlxArray::from_f32(&[2, 2], &[3.0, 0.0, 2.0, 1.0])
        .unwrap()
        .astype(DType::I32)
        .unwrap();
    let embedded = table.embedding(&ids).unwrap();
    assert_eq!(embedded.shape(), vec![2, 2, 3]);
    assert_close(&embedded, &EMBED, 1e-4, "embedding");

    let mask = MlxArray::from_bool(
        &[2, 4],
        &[true, false, false, true, true, false, false, true],
    )
    .unwrap();
    let zeroed = tachyon_mlx::where_scalar(&mask, &x, 0.0).unwrap();
    assert_close(
        &zeroed,
        &[-0.25, 0.0, 0.0, -0.125, -0.375, 0.0, 0.0, -0.25],
        1e-4,
        "where_scalar",
    );
}

#[test]
fn shapes_and_creation_are_exact() {
    let x = matrix(&[2, 6], |i| i as f32);

    assert_eq!(x.reshape(&[3, -1]).unwrap().shape(), vec![3, 4]);
    assert_eq!(x.transpose(&[1, 0]).unwrap().shape(), vec![6, 2]);
    assert_eq!(
        x.transpose(&[1, 0]).unwrap().to_vec_f32().unwrap()[..4],
        [0.0, 6.0, 1.0, 7.0]
    );

    let part = x.slice(&[0, 1], &[2, 3], &[1, 1]).unwrap();
    assert_eq!(part.shape(), vec![2, 2]);
    assert_eq!(part.to_vec_f32().unwrap(), vec![1.0, 2.0, 7.0, 8.0]);

    let left = x.slice(&[0, 0], &[2, 2], &[1, 1]).unwrap();
    let right = x.slice(&[0, 2], &[2, 6], &[1, 1]).unwrap();
    let joined = concatenate(&[&left, &right], 1).unwrap();
    assert_eq!(joined.shape(), vec![2, 6]);
    assert_eq!(
        joined.to_vec_f32().unwrap()[..6],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );

    let parts = x.split(3, 1).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[1].shape(), vec![2, 2]);
    let parts = x.split_at(&[2, 5], 1).unwrap();
    assert_eq!(
        parts.iter().map(MlxArray::shape).collect::<Vec<_>>(),
        vec![vec![2, 2], vec![2, 3], vec![2, 1]]
    );

    let arange = MlxArray::arange(2.0, 10.0, 3.0, DType::I32).unwrap();
    assert_eq!(arange.shape(), vec![3]);
    assert_eq!(arange.to_vec_f32().unwrap(), vec![2.0, 5.0, 8.0]);
    assert_eq!(arange.dtype(), "int32");

    let zeros = MlxArray::zeros(&[2, 3], DType::F32).unwrap();
    assert_eq!(zeros.to_vec_f32().unwrap(), vec![0.0; 6]);
    let full = MlxArray::full(&[2, 2], 1.5, DType::F32).unwrap();
    assert_eq!(full.to_vec_f32().unwrap(), vec![1.5; 4]);
    let empty_mask = MlxArray::zeros_bool(&[2, 2]).unwrap();
    assert_eq!(empty_mask.to_vec_f32().unwrap(), vec![0.0; 4]);
    let full_mask = MlxArray::full_bool(&[2, 2], true).unwrap();
    assert_eq!(full_mask.to_vec_f32().unwrap(), vec![1.0; 4]);
    let from_bool = MlxArray::from_bool(&[3], &[true, false, true]).unwrap();
    assert_eq!(from_bool.to_vec_f32().unwrap(), vec![1.0, 0.0, 1.0]);

    let scores = MlxArray::from_f32(&[4], &[1.0, 5.0, 3.0, 2.0]).unwrap();
    let top = scores.argpartition(2, -1).unwrap().to_vec_f32().unwrap();
    let top: Vec<u32> = top.iter().map(|v| *v as u32).collect();
    let mut head = top[..2].to_vec();
    head.sort_unstable();
    assert_eq!(head, vec![0, 3]);
    let mut tail = top[2..].to_vec();
    tail.sort_unstable();
    assert_eq!(tail, vec![1, 2]);
}

const DEQUANT: [f32; 128] = [
    -1.09375, 0.4375, -1.53125, 0.21875, 1.75, -0.21875, 1.3125, -0.65625, 1.09375, -1.09375,
    0.65625, -1.3125, 0.21875, -1.53125, -0.21875, 1.53125, -0.4375, 1.09375, -0.875, 0.65625,
    -1.3125, 0.4375, -1.53125, 0.0, 1.53125, -0.4375, 1.3125, -0.65625, 0.875, -1.09375, 0.4375,
    -1.53125, 0.21875, 1.75, -0.21875, 1.3125, -0.65625, 1.09375, -1.09375, 0.65625, -1.3125,
    0.21875, -1.53125, -0.21875, 1.53125, -0.4375, 1.09375, -0.875, 0.65625, -1.3125, 0.4375,
    -1.53125, 0.0, 1.53125, -0.4375, 1.3125, -0.65625, 0.875, -1.09375, 0.4375, -1.53125, 0.21875,
    1.75, -0.21875, 1.3125, -0.65625, 1.09375, -1.09375, 0.65625, -1.3125, 0.21875, -1.53125,
    -0.21875, 1.53125, -0.4375, 1.09375, -0.875, 0.65625, -1.3125, 0.4375, -1.53125, 0.0, 1.53125,
    -0.4375, 1.3125, -0.65625, 0.875, -1.09375, 0.4375, -1.53125, 0.21875, 1.75, -0.21875, 1.3125,
    -0.65625, 1.09375, -1.09375, 0.65625, -1.3125, 0.21875, -1.53125, -0.21875, 1.53125, -0.4375,
    1.09375, -0.875, 0.65625, -1.3125, 0.4375, -1.53125, 0.0, 1.53125, -0.4375, 1.3125, -0.65625,
    0.875, -1.09375, 0.4375, -1.53125, 0.21875, 1.75, -0.21875, 1.3125, -0.65625, 1.09375,
    -1.09375, 0.65625, -1.3125,
];

// `mx.quantize(w, 32, 4, "affine")` of
//   w = ((i*13+5) % 29 - 14) / 8 for i in range(128), shape [2, 64]
const WQ_BYTES: [u8; 64] = [
    0x6d, 0x7f, 0x90, 0xb2, 0xd3, 0xe5, 0xf7, 0x19, 0x3a, 0x5c, 0x6e, 0x8f, 0xa1, 0xb2, 0xd4, 0xf6,
    0x07, 0x29, 0x3b, 0x5d, 0x7e, 0x9f, 0xa1, 0xc3, 0xe5, 0xf6, 0x18, 0x2a, 0x4b, 0x6d, 0x7f, 0x90,
    0xb2, 0xd3, 0xe5, 0xf7, 0x19, 0x3a, 0x5c, 0x6e, 0x8f, 0xa1, 0xb2, 0xd4, 0xf6, 0x07, 0x29, 0x3b,
    0x5d, 0x7e, 0x9f, 0xa1, 0xc3, 0xe5, 0xf6, 0x18, 0x2a, 0x4b, 0x6d, 0x7f, 0x90, 0xb2, 0xd3, 0xe5,
];

const SCALES_BYTES: [u8; 16] = [
    0x00, 0x00, 0x60, 0xbe, 0x00, 0x00, 0x60, 0xbe, 0x00, 0x00, 0x60, 0xbe, 0x00, 0x00, 0x60, 0xbe,
];

const BIASES_BYTES: [u8; 16] = [
    0x00, 0x00, 0xe0, 0x3f, 0x00, 0x00, 0xe0, 0x3f, 0x00, 0x00, 0xe0, 0x3f, 0x00, 0x00, 0xe0, 0x3f,
];

#[test]
fn from_bytes_and_dequantize_match_python() {
    let packed = MlxArray::from_bytes(&[2, 8], DType::U32, &WQ_BYTES).unwrap();
    assert_eq!(packed.dtype(), "uint32");
    let scales = MlxArray::from_bytes(&[2, 2], DType::F32, &SCALES_BYTES).unwrap();
    let biases = MlxArray::from_bytes(&[2, 2], DType::F32, &BIASES_BYTES).unwrap();
    let out = packed
        .dequantize(&scales, Some(&biases), 32, 4, "affine")
        .unwrap();
    assert_eq!(out.shape(), vec![2, 64]);
    assert_close(&out, &DEQUANT, 1e-4, "dequantize");

    // Bytes are reinterpreted: f16 1.0, -0.5, 0.25.
    let half =
        MlxArray::from_bytes(&[3], DType::F16, &[0x00, 0x3c, 0x00, 0xb8, 0x00, 0x34]).unwrap();
    assert_eq!(half.to_vec_f32().unwrap(), vec![1.0, -0.5, 0.25]);
    assert!(MlxArray::from_bytes(&[3], DType::F16, &[0, 0]).is_err());
}

#[test]
fn read_i32_returns_int_values_of_any_32_bit_integer_array() {
    let base = MlxArray::from_bytes(
        &[2, 3],
        DType::U32,
        &[7u32, 0, 255, 1, 3, 65_536]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let ids = base.transpose(&[1, 0]).unwrap();
    tachyon_mlx::async_eval(&[&ids]).unwrap();
    assert_eq!(ids.read_i32().unwrap(), vec![7, 1, 0, 3, 255, 65_536]);
    let ints = MlxArray::from_f32(&[3], &[-2.0, 5.0, 9.0])
        .unwrap()
        .astype(DType::I32)
        .unwrap();
    assert_eq!(ints.read_i32().unwrap(), vec![-2, 5, 9]);
}
