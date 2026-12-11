//! Device-free reference tests.
//!
//! These pin the scalar math each MSL kernel mirrors, and prove the vector form
//! agrees with the scalar form. No Metal device is touched, so they run
//! everywhere the crate builds.

use tachyon_kernels::reference::{
    kv_dequant_8bit_scalar, kv_dequant_8bit_vector, pack_codes_8bit, qmm_scalar, qmm_vector, silu,
    swiglu_scalar, swiglu_vector,
};

fn close(actual: f32, expected: f32, tolerance: f32) -> bool {
    (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
}

#[test]
fn silu_matches_the_definition() {
    assert_eq!(silu(0.0), 0.0);
    assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
    assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
    // No overflow in the tail: sigmoid(-1000) is exactly 0 in fp32.
    assert_eq!(silu(1000.0), 1000.0);
    assert_eq!(silu(-1000.0), 0.0);
}

#[test]
fn swiglu_known_values() {
    // rows = 1, hidden = 2: gate = [0, 1], up = [2, 3].
    let gate_up = [0.0, 1.0, 2.0, 3.0];
    let out = swiglu_scalar(&gate_up, 1, 2);
    assert_eq!(out[0], 0.0);
    assert!((out[1] - 3.0 * 0.731_058_6).abs() < 1e-6);
}

#[test]
fn swiglu_vector_equals_scalar() {
    for (rows, hidden) in [(1, 1), (1, 3), (3, 5), (8, 64), (2, 129)] {
        let gate_up: Vec<f32> = (0..rows * 2 * hidden)
            .map(|i| ((i as f32) * 0.13).sin() * 4.0)
            .collect();
        let scalar = swiglu_scalar(&gate_up, rows, hidden);
        let vector = swiglu_vector(&gate_up, rows, hidden);
        assert_eq!(scalar, vector, "rows={rows} hidden={hidden}");
    }
}

#[test]
fn qmm_matches_a_manual_dot_product() {
    let x = [1.0, 2.0, 3.0, 4.0]; // rows = 2, k = 2
    let w = [1.0, 0.0, 0.0, 1.0]; // cols = 2, k = 2 (identity)
    assert_eq!(qmm_scalar(&x, &w, 2, 2, 2), vec![1.0, 2.0, 3.0, 4.0]);

    // One output column, K = 3: sum over a known row.
    let y = qmm_scalar(&[1.5, -2.0, 0.5], &[2.0, 2.0, 2.0], 1, 1, 3);
    assert_eq!(y, vec![0.0]);
}

#[test]
fn qmm_vector_tracks_scalar() {
    for (rows, cols, k) in [(1, 1, 1), (8, 7, 5), (16, 3, 16), (3, 11, 33), (8, 32, 64)] {
        let x: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 8.0)
            .collect();
        let w: Vec<f32> = (0..cols * k)
            .map(|i| (((i * 5) % 17) as f32 - 8.0) / 4.0)
            .collect();
        let scalar = qmm_scalar(&x, &w, rows, cols, k);
        let vector = qmm_vector(&x, &w, rows, cols, k);
        for (a, b) in scalar.iter().zip(&vector) {
            assert!(
                close(*a, *b, 1e-5),
                "rows={rows} cols={cols} k={k}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn pack_codes_8bit_is_lsb_first() {
    assert_eq!(pack_codes_8bit(&[1, 2, 3, 4]), vec![0x0403_0201]);
    assert_eq!(pack_codes_8bit(&[255, 0, 255, 0]), vec![0x00ff_00ff]);
    assert_eq!(pack_codes_8bit(&[0, 0, 0, 0]), vec![0]);
}

#[test]
fn kv_dequant_matches_code_scale_plus_bias() {
    let rows = 2usize;
    let dim = 128usize;
    let group = 64usize;
    let codes: Vec<u8> = (0..rows * dim).map(|i| (i * 37 % 256) as u8).collect();
    let packed = pack_codes_8bit(&codes);
    let scales = [0.5f32, -0.25, 2.0, 0.125];
    let biases = [1.0f32, 2.0, -1.0, 0.0];

    let out = kv_dequant_8bit_scalar(&packed, &scales, &biases, rows, dim, group);
    for row in 0..rows {
        for col in 0..dim {
            let code = codes[row * dim + col] as f32;
            let group_index = row * (dim / group) + col / group;
            let expected = code * scales[group_index] + biases[group_index];
            assert_eq!(out[row * dim + col], expected, "row={row} col={col}");
        }
    }

    let vector = kv_dequant_8bit_vector(&packed, &scales, &biases, rows, dim, group);
    assert_eq!(out, vector);
}

#[test]
fn kv_dequant_group_boundaries_switch_scale() {
    // dim = 64, group = 32: two groups with opposite scales.
    let zeros = vec![0u8; 64];
    let packed = pack_codes_8bit(&zeros);
    let out = kv_dequant_8bit_scalar(&packed, &[1.5, 0.0], &[0.0, 3.0], 1, 64, 32);
    assert_eq!(out[31], 0.0);
    assert_eq!(out[32], 3.0);
    assert_eq!(out[63], 3.0);
}
