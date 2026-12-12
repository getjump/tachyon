//! Source-based MSL kernels (`mx::fast::metal_kernel`) and `mx::logaddexp`.
//!
//! The GPU tests skip when MLX reports no Metal device; the logaddexp golden
//! runs on whatever `compute_device()` picks (GPU here, CPU otherwise).

use tachyon_core::DType;
use tachyon_mlx::{
    MetalKernelOptions, MetalOutput, MlxArray, TemplateArg, eval, metal_available, metal_kernel,
};

fn add_kernel() -> tachyon_mlx::MetalKernel {
    metal_kernel(
        "tachyon_test_add",
        &["a", "b"],
        &["out"],
        "uint e = thread_position_in_grid.x; out[e] = a[e] + b[e];",
        &MetalKernelOptions::default(),
    )
    .unwrap()
}

#[test]
fn source_add_kernel_matches_rust_add() {
    if !metal_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let a_values = [0.5_f32, -1.0, 2.25, 3.0, -4.5, 0.0, 1.75, -0.25];
    let b_values = [1.5_f32, -0.5, -3.25, 4.0, 0.0, 2.0, -1.75, 0.5];
    let a = MlxArray::from_f32(&[8], &a_values).unwrap();
    let b = MlxArray::from_f32(&[8], &b_values).unwrap();
    let kernel = add_kernel();
    let outputs = kernel
        .apply(
            &[&a, &b],
            &[MetalOutput {
                shape: vec![8],
                dtype: DType::F32,
            }],
            [8, 1, 1],
            [32, 1, 1],
            &[],
            None,
            false,
        )
        .unwrap();
    assert_eq!(outputs.len(), 1);
    eval(&outputs).unwrap();
    let got = outputs[0].to_vec_f32().unwrap();
    let want: Vec<f32> = a_values
        .iter()
        .zip(b_values.iter())
        .map(|(x, y)| x + y)
        .collect();
    assert_eq!(got, want);
}

#[test]
fn source_kernel_with_dtype_template_matches_rust_add() {
    if !metal_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let a_values = [1.0_f32, -2.0, 0.0, 3.5, -0.5, 7.0];
    let b_values = [2.0_f32, -1.0, 5.0, -3.5, 0.25, -6.0];
    let a = MlxArray::from_f32(&[6], &a_values).unwrap();
    let b = MlxArray::from_f32(&[6], &b_values).unwrap();
    let kernel = metal_kernel(
        "tachyon_test_add_template",
        &["a", "b"],
        &["out"],
        "uint e = thread_position_in_grid.x; T s = a[e] + b[e]; out[e] = s;",
        &MetalKernelOptions::default(),
    )
    .unwrap();
    let outputs = kernel
        .apply(
            &[&a, &b],
            &[MetalOutput {
                shape: vec![6],
                dtype: DType::F32,
            }],
            [6, 1, 1],
            [32, 1, 1],
            &[("T", TemplateArg::DType(DType::F32))],
            None,
            false,
        )
        .unwrap();
    eval(&outputs).unwrap();
    let got = outputs[0].to_vec_f32().unwrap();
    let want: Vec<f32> = a_values
        .iter()
        .zip(b_values.iter())
        .map(|(x, y)| x + y)
        .collect();
    assert_eq!(got, want);
}

/// Goldens from MLX 0.32.4 Python, same `compute_device()` path:
///   mx.logaddexp(mx.array(A, mx.float32), mx.array(B, mx.float32))
const A: [f32; 16] = [
    0.0, -1.125, 0.625, -0.5, 1.25, 0.125, -1.0, 0.75, -0.375, 1.375, 0.25, -0.875, 0.875, -0.25,
    -1.375, 0.375,
];
const B: [f32; 16] = [
    -0.5, -1.5, 2.25, 1.25, 0.25, -0.75, -1.75, 2.0, 1.0, 0.0, -1.0, -2.0, 1.75, 0.75, -0.25, -1.25,
];
const LOGADDEXP: [f32; 16] = [
    0.474_077,
    -0.601_876_74,
    2.429_744_7,
    1.410_224_2,
    1.563_261_7,
    0.473_444_58,
    -0.613_129,
    2.251_929,
    1.225_412_6,
    1.600_412_6,
    0.501_929_04,
    -0.593_849_9,
    2.098_444_5,
    1.063_261_7,
    0.031_150_132,
    0.554_744_6,
];

#[test]
fn logaddexp_matches_python() {
    let a = MlxArray::from_f32(&[16], &A).unwrap();
    let b = MlxArray::from_f32(&[16], &B).unwrap();
    let out = a.logaddexp(&b).unwrap();
    out.eval().unwrap();
    let got = out.to_vec_f32().unwrap();
    assert_eq!(got.len(), LOGADDEXP.len());
    for (i, (got, want)) in got.iter().zip(LOGADDEXP.iter()).enumerate() {
        assert!(
            (got - want).abs() <= 1e-6,
            "logaddexp[{i}]: got {got} want {want}"
        );
    }
}
