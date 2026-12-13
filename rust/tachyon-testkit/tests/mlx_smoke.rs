//! Optional MLX runtime smoke test.
//!
//! Off by default: it initialises Metal. It never loads a checkpoint. Needs
//! the `mlx` feature (default) and an explicit opt-in:
//! `TACHYON_RUN_MLX=1 cargo test -p tachyon-testkit --test mlx_smoke -- --ignored`.
//!
//! `#[ignore]` rather than a silent early return: a test that returns without
//! doing anything still reports `ok`, which hides the fact that nothing ran.

#![cfg(feature = "mlx")]

#[test]
#[ignore = "starts Metal and needs an MLX install; set TACHYON_RUN_MLX=1"]
fn mlx_probe_reports_a_runtime() {
    if std::env::var("TACHYON_RUN_MLX").as_deref() != Ok("1") {
        eprintln!("skipping MLX probe; set TACHYON_RUN_MLX=1 to run");
        return;
    }
    let probe = tachyon_mlx::probe();
    assert!(!probe.version.is_empty(), "MLX version is empty");
    assert!(!probe.device.is_empty(), "MLX device is empty");
    assert!(probe.qmm_ms.is_finite(), "MLX probe latency is not finite");
}

#[test]
#[ignore = "starts Metal and needs an MLX install; set TACHYON_RUN_MLX=1"]
fn mlx_array_shape_and_roundtrip() {
    if std::env::var("TACHYON_RUN_MLX").as_deref() != Ok("1") {
        eprintln!("skipping MLX array roundtrip; set TACHYON_RUN_MLX=1 to run");
        return;
    }
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let array = tachyon_mlx::MlxArray::from_f32(&[2, 3], &values).expect("from_f32");
    assert_eq!(array.shape(), vec![2, 3]);
    array.eval().expect("eval");
    assert_eq!(array.to_vec_f32().expect("to_vec"), values);
}
