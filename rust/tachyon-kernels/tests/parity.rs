//! Device parity: the compiled kernel against the Rust reference.
//!
//! Skipped with a message when the host has no Metal device, so the suite is
//! green on a machine without a GPU. When a device exists, every kernel runs on
//! the embedded `tachyon.metallib` and its output is compared to
//! [`tachyon_kernels::reference`].

#![cfg(target_os = "macos")]

use tachyon_kernels::device::{self, Buffer};
use tachyon_kernels::{dispatch, reference};

fn require_device() -> bool {
    if device::available() {
        return true;
    }
    eprintln!("SKIP device parity: no Metal device on this host");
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

#[test]
fn swiglu_kernel_matches_reference() {
    if !require_device() {
        return;
    }

    for (rows, hidden) in [(1u32, 1u32), (4, 37), (8, 128), (16, 64)] {
        let gate_up: Vec<f32> = (0..rows as usize * 2 * hidden as usize)
            .map(|i| ((i as f32) * 0.07).sin() * 3.0)
            .collect();
        let expected = reference::swiglu_scalar(&gate_up, rows as usize, hidden as usize);

        let (grid, threadgroup) = dispatch::swiglu_plan(rows, hidden).expect("swiglu plan");
        let mut buffers = [
            Buffer::from_f32(&gate_up),
            Buffer::zeroed(expected.len()),
            Buffer::from_u32(&[rows]),
            Buffer::from_u32(&[hidden]),
        ];
        device::run(dispatch::SWIGLU, &mut buffers, grid, threadgroup)
            .unwrap_or_else(|error| panic!("swiglu {rows}x{hidden}: {error}"));

        let actual = buffers[1].to_f32();
        let error = max_abs_error(&actual, &expected);
        assert!(
            error <= 2e-5 * max_abs(&expected).max(1.0),
            "swiglu {rows}x{hidden}: max abs error {error}"
        );
    }
}

#[test]
fn tile_kernels_match_reference() {
    if !require_device() {
        return;
    }

    // (rows, cols, k): M=8 with a K tail, M=16 with a different tail.
    for (rows, cols, k) in [(8u32, 64u32, 33u32), (16, 96, 40)] {
        let x: Vec<f32> = (0..rows as usize * k as usize)
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 8.0)
            .collect();
        let w: Vec<f32> = (0..cols as usize * k as usize)
            .map(|i| (((i * 5) % 17) as f32 - 8.0) / 4.0)
            .collect();
        let expected = reference::qmm_scalar(&x, &w, rows as usize, cols as usize, k as usize);

        let plan = dispatch::tile_plan(rows, cols, k).expect("tile plan");
        let mut buffers = [
            Buffer::from_f32(&x),
            Buffer::from_f32(&w),
            Buffer::zeroed(expected.len()),
            Buffer::from_u32(&[rows]),
            Buffer::from_u32(&[cols]),
            Buffer::from_u32(&[k]),
        ];
        device::run(
            plan.kernel.symbol(),
            &mut buffers,
            plan.grid,
            plan.threadgroup,
        )
        .unwrap_or_else(|error| panic!("tile {rows}x{cols}x{k}: {error}"));

        let actual = buffers[2].to_f32();
        let error = max_abs_error(&actual, &expected);
        assert!(
            error <= 1e-4 * max_abs(&expected).max(1.0),
            "tile {rows}x{cols}x{k}: max abs error {error}"
        );
    }
}

#[test]
fn kv_dequant_kernel_matches_reference() {
    if !require_device() {
        return;
    }

    let (rows, dim, group) = (3usize, 128usize, 64usize);
    let codes: Vec<u8> = (0..rows * dim).map(|i| (i * 37 % 256) as u8).collect();
    let packed = reference::pack_codes_8bit(&codes);
    let scales: Vec<f32> = (0..rows * dim / group)
        .map(|i| 0.25 + (i as f32) * 0.5)
        .collect();
    let biases: Vec<f32> = (0..rows * dim / group)
        .map(|i| -1.0 + (i as f32) * 0.25)
        .collect();
    let expected = reference::kv_dequant_8bit_scalar(&packed, &scales, &biases, rows, dim, group);

    let plan = dispatch::kv_plan(rows as u32, dim as u32, group as u32).expect("kv plan");
    let mut buffers = [
        Buffer::from_u32(&packed),
        Buffer::from_f32(&scales),
        Buffer::from_f32(&biases),
        Buffer::zeroed(expected.len()),
        Buffer::from_u32(&[rows as u32]),
        Buffer::from_u32(&[dim as u32]),
        Buffer::from_u32(&[group as u32]),
    ];
    device::run(
        dispatch::KV_DEQUANT,
        &mut buffers,
        plan.grid,
        plan.threadgroup,
    )
    .unwrap_or_else(|error| panic!("kv dequant: {error}"));

    let actual = buffers[3].to_f32();
    let error = max_abs_error(&actual, &expected);
    assert!(
        error <= 1e-6 * max_abs(&expected).max(1.0),
        "kv dequant: max abs error {error}"
    );
}

#[test]
fn unknown_kernel_is_a_reported_error() {
    if !require_device() {
        return;
    }
    let mut buffers = [Buffer::from_u32(&[1])];
    let error = device::run("no_such_kernel", &mut buffers, (1, 1, 1), (1, 1, 1))
        .expect_err("missing symbol must fail");
    assert!(error.contains("kernel"), "unexpected error: {error}");
}

#[test]
fn unsupported_paths_are_explicit() {
    // Device-free: the report and the tests share one list.
    assert!(dispatch::tile_plan(17, 64, 32).is_none());
    assert!(dispatch::tile_plan(0, 64, 32).is_none());
    assert!(dispatch::kv_plan(1, 96, 64).is_none());
    assert!(dispatch::kv_plan(1, 128, 48).is_none());
    assert!(dispatch::swiglu_plan(0, 64).is_none());

    let paths = dispatch::unsupported_paths();
    assert!(paths.len() >= 5);
    eprintln!("unsupported kernel paths:");
    for path in paths {
        eprintln!("  - {path}");
    }
}
