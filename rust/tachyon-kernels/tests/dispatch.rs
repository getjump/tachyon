//! Device-gated parity for the source dispatch path
//! (`tachyon_mlx::metal_kernel`).
//!
//! The metallib parity tests (`tests/parity.rs`) run the precompiled artifact;
//! this file runs the same bodies as JIT MSL sources with MLX-generated
//! signatures. Skipped with a message when the host has no Metal device, so the
//! suite stays green without a GPU.

use tachyon_core::DType;
use tachyon_kernels::gate::Gate;
use tachyon_kernels::source::{KernelDispatch, KernelKind};
use tachyon_kernels::{dispatch, reference};
use tachyon_mlx::{MlxArray, metal_available};

fn require_device() -> bool {
    if metal_available() {
        return true;
    }
    eprintln!("SKIP source dispatch parity: no Metal device on this host");
    false
}

fn max_abs_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs(expected: &[f32]) -> f32 {
    expected.iter().fold(0.0f32, |acc, v| acc.max(v.abs()))
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[test]
fn source_swiglu_matches_reference() {
    if !require_device() {
        return;
    }
    let kernel = KernelDispatch::compile(KernelKind::Swiglu).expect("compile swiglu source");
    assert_eq!(kernel.gate(), Gate::Reject);

    for (rows, hidden) in [(1u32, 1u32), (4, 37), (8, 128), (16, 64)] {
        let gate_up: Vec<f32> = (0..rows as usize * 2 * hidden as usize)
            .map(|i| ((i as f32) * 0.07).sin() * 3.0)
            .collect();
        let expected = reference::swiglu_scalar(&gate_up, rows as usize, hidden as usize);

        let input =
            MlxArray::from_f32(&[rows as usize, 2 * hidden as usize], &gate_up).expect("input");
        let output = kernel
            .swiglu(&input, rows, hidden)
            .unwrap_or_else(|error| panic!("swiglu {rows}x{hidden}: {error}"));
        assert_eq!(output.shape(), vec![rows as usize, hidden as usize]);
        output.eval().expect("eval swiglu");
        let actual = output.to_vec_f32().expect("read swiglu");

        let error = max_abs_error(&actual, &expected);
        assert!(
            error <= 2e-5 * max_abs(&expected).max(1.0),
            "swiglu {rows}x{hidden}: max abs error {error}"
        );
    }
}

#[test]
fn source_tile_matches_reference() {
    if !require_device() {
        return;
    }

    // (rows, cols, k): M=8 with a K tail, M=16 with a different tail.
    for (rows, cols, k) in [(8u32, 64u32, 33u32), (16, 96, 40)] {
        let plan = dispatch::tile_plan(rows, cols, k).expect("tile plan");
        let kind = KernelKind::from_tile_kernel(plan.kernel);
        let kernel = KernelDispatch::compile(kind).expect("compile tile source");

        let x: Vec<f32> = (0..rows as usize * k as usize)
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 8.0)
            .collect();
        let w: Vec<f32> = (0..cols as usize * k as usize)
            .map(|i| (((i * 5) % 17) as f32 - 8.0) / 4.0)
            .collect();
        let expected = reference::qmm_scalar(&x, &w, rows as usize, cols as usize, k as usize);

        let x_arr = MlxArray::from_f32(&[rows as usize, k as usize], &x).expect("x");
        let w_arr = MlxArray::from_f32(&[cols as usize, k as usize], &w).expect("w");
        let output = kernel
            .tile(&x_arr, &w_arr, plan)
            .unwrap_or_else(|error| panic!("tile {rows}x{cols}x{k}: {error}"));
        assert_eq!(output.shape(), vec![rows as usize, cols as usize]);
        output.eval().expect("eval tile");
        let actual = output.to_vec_f32().expect("read tile");

        let error = max_abs_error(&actual, &expected);
        assert!(
            error <= 1e-4 * max_abs(&expected).max(1.0),
            "tile {rows}x{cols}x{k}: max abs error {error}"
        );
    }
}

#[test]
fn source_kv_dequant_matches_reference() {
    if !require_device() {
        return;
    }

    let (rows, dim, group) = (3usize, 128usize, 64usize);
    let plan = dispatch::kv_plan(rows as u32, dim as u32, group as u32).expect("kv plan");
    let kernel = KernelDispatch::compile(KernelKind::KvDequant).expect("compile kv source");

    let codes: Vec<u8> = (0..rows * dim).map(|i| (i * 37 % 256) as u8).collect();
    let packed = reference::pack_codes_8bit(&codes);
    let scales: Vec<f32> = (0..rows * dim / group)
        .map(|i| 0.25 + (i as f32) * 0.5)
        .collect();
    let biases: Vec<f32> = (0..rows * dim / group)
        .map(|i| -1.0 + (i as f32) * 0.25)
        .collect();
    let expected = reference::kv_dequant_8bit_scalar(&packed, &scales, &biases, rows, dim, group);

    let packed_arr =
        MlxArray::from_bytes(&[rows, dim / 4], DType::U32, &u32_bytes(&packed)).expect("packed");
    let scales_arr = MlxArray::from_f32(&[rows, dim / group], &scales).expect("scales");
    let biases_arr = MlxArray::from_f32(&[rows, dim / group], &biases).expect("biases");
    let output = kernel
        .kv_dequant(&packed_arr, &scales_arr, &biases_arr, plan)
        .expect("kv dequant");
    assert_eq!(output.shape(), vec![rows, dim]);
    output.eval().expect("eval kv dequant");
    let actual = output.to_vec_f32().expect("read kv dequant");

    let error = max_abs_error(&actual, &expected);
    assert!(
        error <= 1e-6 * max_abs(&expected).max(1.0),
        "kv dequant: max abs error {error}"
    );
}
