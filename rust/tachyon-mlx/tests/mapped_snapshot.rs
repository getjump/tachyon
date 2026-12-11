//! `MappedFile`: prefix-snapshot arrays that alias a file mapping, and the
//! mapping's lifetime (released with the last array, not kept by a registry).
#![cfg(target_os = "macos")]

use std::sync::Mutex;

use tachyon_core::DType;
use tachyon_mlx::{MappedFile, MlxArray, eval, snapshot_maps_live};

const PAGE: usize = 16384;

/// The live-mapping counter is process-wide; tests that map serialize here.
static MAPS: Mutex<()> = Mutex::new(());

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("tachyon-snapmap-{}-{name}", std::process::id()))
}

fn bf16_bytes(vals: impl Iterator<Item = f32>) -> Vec<u8> {
    vals.flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// A bf16 tensor at a page-aligned offset, an f32 tensor at a 4-byte (not
/// page) aligned offset right after it, and a tail; returns the file bytes
/// and both offsets.
fn fixture(name: &str) -> (std::path::PathBuf, Vec<u8>, usize, usize) {
    let mut bytes = vec![0xA5u8; PAGE];
    let a_off = bytes.len();
    bytes.extend_from_slice(&bf16_bytes((0..3 * 5000).map(|i| (i % 97) as f32 - 40.0)));
    bytes.extend_from_slice(&[1, 2, 3, 4]);
    let b_off = bytes.len();
    for i in 0..4096u32 {
        bytes.extend_from_slice(&(i as f32 * 0.5 - 3.0).to_le_bytes());
    }
    bytes.extend_from_slice(&[7u8; 13]);
    let path = tmp(name);
    std::fs::write(&path, &bytes).unwrap();
    (path, bytes, a_off, b_off)
}

#[test]
fn mapped_arrays_hold_the_file_bytes_and_are_never_donated() {
    let _g = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let (path, bytes, a_off, b_off) = fixture("same");
    let map = MappedFile::open(&path).unwrap();
    assert_eq!(map.bytes(), &bytes[..]);
    let a = map.array(a_off as u64, &[3, 5000], DType::BF16).unwrap();
    let b = map.array(b_off as u64, &[64, 64], DType::F32).unwrap();
    assert_eq!(a.to_bytes().unwrap(), &bytes[a_off..a_off + 30_000]);
    assert_eq!(b.to_bytes().unwrap(), &bytes[b_off..b_off + 4 * 4096]);
    let copy =
        MlxArray::from_bytes(&[64, 64], DType::F32, &bytes[b_off..b_off + 4 * 4096]).unwrap();
    assert!(!b.is_donatable().unwrap());
    // Ops that would reuse a donatable input: right result, file untouched.
    let doubled = b.add(&b).unwrap();
    let again = doubled.add(&b).unwrap();
    let want = copy.add(&copy).unwrap().add(&copy).unwrap();
    eval(&[again.try_clone().unwrap(), want.try_clone().unwrap()]).unwrap();
    assert_eq!(again.to_bytes().unwrap(), want.to_bytes().unwrap());
    drop((a, b, doubled, again));
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn unaligned_empty_and_out_of_range_requests_error() {
    let _g = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let (path, bytes, a_off, _) = fixture("bad");
    let map = MappedFile::open(&path).unwrap();
    assert!(
        map.array(a_off as u64 + 1, &[4], DType::BF16).is_err(),
        "odd offset"
    );
    assert!(
        map.array(2, &[4], DType::F32).is_err(),
        "2-byte offset for f32"
    );
    assert!(map.array(0, &[0], DType::F32).is_err(), "empty tensor");
    assert!(
        map.array((bytes.len() - 8) as u64, &[4], DType::F32)
            .is_err(),
        "past the end"
    );
    assert!(
        map.array(u64::MAX - 1, &[1], DType::BF16).is_err(),
        "offset overflow"
    );
    assert!(map.array(0, &[1 << 30], DType::F32).is_err());
    drop(map);
    assert!(MappedFile::open(&path.with_extension("nope")).is_err());
    std::fs::write(&path, b"").unwrap();
    assert!(MappedFile::open(&path).is_err(), "empty file");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_last_array_unmaps_the_file_even_after_unlink() {
    let _g = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let base = snapshot_maps_live();
    let (path, bytes, a_off, b_off) = fixture("release");
    let map = MappedFile::open(&path).unwrap();
    assert_eq!(snapshot_maps_live(), base + 1);
    let a = map.array(a_off as u64, &[3, 5000], DType::BF16).unwrap();
    let b = map.array(b_off as u64, &[4096], DType::F32).unwrap();
    let view = b.reshape(&[64, 64]).unwrap();
    drop(b);
    drop(map);
    // Evicted while in use: the inode lives on through the mapping.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(snapshot_maps_live(), base + 1, "arrays keep the mapping");
    assert_eq!(a.to_bytes().unwrap(), &bytes[a_off..a_off + 30_000]);
    drop(a);
    assert_eq!(
        snapshot_maps_live(),
        base + 1,
        "the reshaped view still holds it"
    );
    assert_eq!(view.to_bytes().unwrap(), &bytes[b_off..b_off + 4 * 4096]);
    drop(view);
    // A finished command buffer lets go of its arrays in its completion
    // handler, on a Metal thread, so the last release can trail by a moment.
    let t0 = std::time::Instant::now();
    while snapshot_maps_live() != base && t0.elapsed().as_secs() < 5 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    eprintln!("unmapped {:?} after the last drop", t0.elapsed());
    assert_eq!(snapshot_maps_live(), base, "unmapped with the last array");
}
