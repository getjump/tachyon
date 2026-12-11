//! `MlxArray::from_mapped_file`: no-copy views over a read-only file mapping.
#![cfg(target_os = "macos")]

use std::io::Write;

use tachyon_core::DType;
use tachyon_mlx::{MlxArray, eval, mapped_weight_bytes};

const PAGE: usize = 16384;

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("tachyon-mapped-{}-{name}", std::process::id()))
}

/// f32 values `i * 0.25 + 1` at an unaligned (4-byte only) offset of a file
/// that spans several pages; returns (path, offset, values).
fn fixture(name: &str, count: usize, offset: usize) -> (std::path::PathBuf, Vec<f32>) {
    let values: Vec<f32> = (0..count).map(|i| i as f32 * 0.25 + 1.0).collect();
    let mut bytes = vec![0xA5u8; offset];
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.resize(bytes.len() + 3 * PAGE, 0x5A);
    let path = tmp(name);
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
    (path, values)
}

#[test]
fn mapped_view_matches_the_copy_and_is_never_donated() {
    let (path, values) = fixture("a", 3 * PAGE / 4 + 7, 4 * 1237);
    let before = std::fs::read(&path).unwrap();
    let shape = [values.len() / 7, 7];
    let n = shape[0] * shape[1];
    let tail = n * 4;
    assert!(tail <= values.len() * 4);
    let offset = 4 * 1237;
    let mapped = MlxArray::from_mapped_file(&path, offset as u64, &shape, DType::F32).unwrap();
    assert_eq!(mapped.shape(), shape);
    assert!(mapped_weight_bytes() >= tail as u64);
    assert_eq!(mapped.to_vec_f32().unwrap(), values[..n].to_vec());

    assert!(!mapped.is_donatable().unwrap());
    // An op that would reuse a donatable input in place: the result is
    // right and the read-only mapping (a write would SIGSEGV) is untouched.
    let doubled = mapped.add(&mapped).unwrap();
    let again = doubled.add(&mapped).unwrap();
    eval(&[doubled.try_clone().unwrap(), again.try_clone().unwrap()]).unwrap();
    let want: Vec<f32> = values[..n].iter().map(|v| v * 3.0).collect();
    assert_eq!(again.to_vec_f32().unwrap(), want);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn mapped_bf16_view_at_two_byte_alignment() {
    let name = "b";
    let offset = 4 * 100 + 2;
    let mut bytes = vec![0u8; offset];
    let vals: Vec<f32> = (0..5000).map(|i| (i % 64) as f32).collect();
    for v in &vals {
        bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    bytes.resize(bytes.len() + PAGE, 0);
    let path = tmp(name);
    std::fs::write(&path, &bytes).unwrap();
    let mapped = MlxArray::from_mapped_file(&path, offset as u64, &[50, 100], DType::BF16).unwrap();
    let got = mapped.astype(DType::F32).unwrap().to_vec_f32().unwrap();
    assert_eq!(got, vals);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn misaligned_and_out_of_range_requests_error() {
    let (path, _) = fixture("c", 64, 8);
    assert!(MlxArray::from_mapped_file(&path, 9, &[4], DType::F32).is_err());
    assert!(MlxArray::from_mapped_file(&path, 8, &[1 << 30], DType::F32).is_err());
    assert!(MlxArray::from_mapped_file(&path.with_extension("nope"), 0, &[4], DType::F32).is_err());
    let _ = std::fs::remove_file(&path);
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

fn bf16_bytes(vals: impl Iterator<Item = f32>) -> Vec<u8> {
    vals.flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// Tensor addresses that are naturally aligned (4 bytes for u32, 2 for bf16)
/// but not 16-byte aligned, as in the real shards: the Metal kernels must
/// read them exactly like an aligned copy.
#[test]
fn quantized_matmul_over_natural_alignments_matches_the_copy() {
    let (n, k, group, e) = (64usize, 512usize, 64usize, 4usize);
    let mut seed = 7u64;
    let words: Vec<u8> = (0..e * n * k / 8)
        .flat_map(|_| lcg(&mut seed).to_le_bytes())
        .collect();
    let scales = bf16_bytes((0..e * n * k / group).map(|i| 0.01 + (i % 13) as f32 * 0.002));
    let biases = bf16_bytes((0..e * n * k / group).map(|i| -0.05 + (i % 7) as f32 * 0.01));
    let x_vals = bf16_bytes((0..16 * k).map(|i| ((i * 31 % 17) as f32 - 8.0) / 8.0));
    let x = MlxArray::from_bytes(&[16, k], DType::BF16, &x_vals).unwrap();
    let idx = MlxArray::from_bytes(
        &[16, 2],
        DType::U32,
        &(0..32u32)
            .flat_map(|i| (i % e as u32).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let ws = [e, n, k / 8];
    let ss = [e, n, k / group];
    for (residue, gap) in [(0usize, 0usize), (4, 0), (8, 2), (12, 2)] {
        let mut bytes = vec![0u8; PAGE + residue];
        let w_off = bytes.len();
        bytes.extend_from_slice(&words);
        bytes.extend_from_slice(&vec![0u8; gap]);
        let s_off = bytes.len();
        bytes.extend_from_slice(&scales);
        let b_off = bytes.len();
        bytes.extend_from_slice(&biases);
        bytes.resize(bytes.len() + PAGE, 0);
        let path = tmp(&format!("q{residue}"));
        std::fs::write(&path, &bytes).unwrap();
        let w = MlxArray::from_mapped_file(&path, w_off as u64, &ws, DType::U32)
            .unwrap_or_else(|e| panic!("w residue {residue} off {w_off}: {e}"));
        let s = MlxArray::from_mapped_file(&path, s_off as u64, &ss, DType::BF16)
            .unwrap_or_else(|e| panic!("s residue {residue} off {s_off}: {e}"));
        let b = MlxArray::from_mapped_file(&path, b_off as u64, &ss, DType::BF16)
            .unwrap_or_else(|e| panic!("b residue {residue} off {b_off}: {e}"));
        let wc = MlxArray::from_bytes(&ws, DType::U32, &words).unwrap();
        let sc = MlxArray::from_bytes(&ss, DType::BF16, &scales).unwrap();
        let bc = MlxArray::from_bytes(&ss, DType::BF16, &biases).unwrap();
        for rows in [1usize, 16] {
            let xr = x.slice(&[0, 0], &[rows as i32, k as i32], &[1, 1]).unwrap();
            let ir = idx
                .slice(&[0, 0], &[rows as i32, k as i32], &[1, 1])
                .unwrap();
            let xe = xr.reshape(&[rows as i64, 1, 1, k as i64]).unwrap();
            let got = tachyon_mlx::gather_qmm(
                &xe,
                &w,
                &s,
                Some(&b),
                Some(&ir),
                true,
                group as i32,
                4,
                "affine",
                false,
            )
            .unwrap();
            let want = tachyon_mlx::gather_qmm(
                &xe,
                &wc,
                &sc,
                Some(&bc),
                Some(&ir),
                true,
                group as i32,
                4,
                "affine",
                false,
            )
            .unwrap();
            let got = got.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            let want = want.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            assert_eq!(got, want, "gather_qmm residue {residue} rows {rows}");
        }
        let w0 = w
            .slice(&[0, 0, 0], &[1, n as i32, (k / 8) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / 8) as i64])
            .unwrap();
        let s0 = s
            .slice(&[0, 0, 0], &[1, n as i32, (k / group) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / group) as i64])
            .unwrap();
        let b0 = b
            .slice(&[0, 0, 0], &[1, n as i32, (k / group) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / group) as i64])
            .unwrap();
        let w0c = wc
            .slice(&[0, 0, 0], &[1, n as i32, (k / 8) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / 8) as i64])
            .unwrap();
        let s0c = sc
            .slice(&[0, 0, 0], &[1, n as i32, (k / group) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / group) as i64])
            .unwrap();
        let b0c = bc
            .slice(&[0, 0, 0], &[1, n as i32, (k / group) as i32], &[1, 1, 1])
            .unwrap()
            .reshape(&[n as i64, (k / group) as i64])
            .unwrap();
        for rows in [1usize, 16] {
            let xr = x.slice(&[0, 0], &[rows as i32, k as i32], &[1, 1]).unwrap();
            let got = tachyon_mlx::qmm(&xr, &w0, &s0, Some(&b0), true, group as i32, 4, "affine")
                .unwrap();
            let want =
                tachyon_mlx::qmm(&xr, &w0c, &s0c, Some(&b0c), true, group as i32, 4, "affine")
                    .unwrap();
            let got = got.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            let want = want.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            assert_eq!(got, want, "qmm residue {residue} rows {rows}");
        }
        let _ = std::fs::remove_file(&path);
    }
}
