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
    0.4740769863128662,
    -0.6018767356872559,
    2.4297447204589844,
    1.410224199295044,
    1.5632617473602295,
    0.4734445810317993,
    -0.6131290197372437,
    2.2519290447235107,
    1.2254126071929932,
    1.6004126071929932,
    0.5019290447235107,
    -0.5938498973846436,
    2.0984444618225098,
    1.0632617473602295,
    0.031150132417678833,
    0.5547446012496948,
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
