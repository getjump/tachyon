//! HostRows gathers: CPU-stream node and host-thread copy.
//!
//! A served backend died with SIGSEGV in `objc_msgSend` inside the HostGather
//! CPU task after GPU command buffer errors: a failed GPU
//! consumer drops the gathered output before the CPU task has run. That
//! trigger (a watchdog timeout in MLX's `fence_wait`) is not reproduced here;
//! the zero-cache loop guards the normal path, where every freed buffer is
//! released at once and a premature free crashes or breaks a sum.

use std::io::Write;

use tachyon_core::DType;
use tachyon_mlx::{HostColumn, HostRows, MlxArray, async_eval, eval, memory_set_cache_limit};

const ROWS: u64 = 8192;
const WIDE: usize = 64; // u32 items per row of column 0
const N: usize = 2048; // rows per gather

fn wide(r: u64, j: usize) -> u32 {
    ((r + j as u64) % 3) as u32
}

fn narrow(r: u64) -> f32 {
    (r % 7) as f32
}

fn table() -> (std::path::PathBuf, HostRows) {
    // One directory per table: the tests of this binary run in parallel and
    // must not truncate each other's file.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "tachyon-host-rows-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rows.bin");
    let mut f = std::fs::File::create(&path).unwrap();
    for r in 0..ROWS {
        for j in 0..WIDE {
            f.write_all(&wide(r, j).to_le_bytes()).unwrap();
        }
    }
    for r in 0..ROWS {
        for _ in 0..4 {
            f.write_all(&narrow(r).to_le_bytes()).unwrap();
        }
    }
    drop(f);
    let wide_bytes = (WIDE * 4) as u64;
    let columns = [
        HostColumn {
            parts: vec![(0, 0)],
            row_bytes: wide_bytes,
            dtype: DType::U32,
        },
        HostColumn {
            parts: vec![(0, ROWS * wide_bytes)],
            row_bytes: 16,
            dtype: DType::F32,
        },
    ];
    let rows = HostRows::new(std::slice::from_ref(&path), &[ROWS], &columns).unwrap();
    (dir, rows)
}

fn expected(start: u64) -> (f32, f32) {
    let mut w = 0u64;
    let mut n = 0.0f32;
    for r in start..start + N as u64 {
        for j in 0..WIDE {
            w += u64::from(wide(r, j));
        }
        n += 4.0 * narrow(r);
    }
    (w as f32, n)
}

#[test]
fn host_gather_survives_a_zero_cache() {
    let previous = memory_set_cache_limit(0);
    let (dir, rows) = table();
    let mut pending: Vec<(u64, MlxArray, MlxArray)> = Vec::new();
    for it in 0..1500u64 {
        let start = (it * 97) % (ROWS - N as u64);
        // Indices made on the GPU, like the model's (lazy, other stream).
        let idx =
            MlxArray::arange(start as f64, (start + N as u64) as f64, 1.0, DType::I32).unwrap();
        let mut cols = rows.gather(&idx).unwrap().into_iter();
        let (w, n) = (cols.next().unwrap(), cols.next().unwrap());
        // Only the GPU reductions keep the gathered rows; the host drops them now.
        let ws = w.astype(DType::F32).unwrap().sum(&[0, 1], false).unwrap();
        let ns = n.sum(&[0, 1], false).unwrap();
        drop((w, n, idx));
        async_eval(&[&ws, &ns]).unwrap();
        pending.push((start, ws, ns));
        if pending.len() == 8 {
            for (start, ws, ns) in pending.drain(..) {
                eval(&[ws.clone(), ns.clone()]).unwrap();
                let (want_w, want_n) = expected(start);
                assert_eq!(
                    ws.to_vec_f32().unwrap(),
                    vec![want_w],
                    "wide sum at {start}"
                );
                assert_eq!(
                    ns.to_vec_f32().unwrap(),
                    vec![want_n],
                    "narrow sum at {start}"
                );
            }
        }
    }
    memory_set_cache_limit(previous);
    drop(rows);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn gather_host_matches_the_cpu_stream_gather() {
    let (dir, rows) = table();
    // In-range rows plus rows past either end, which read as zeros.
    let mut idx: Vec<i32> = (0..96)
        .map(|i| (i * 131 % ROWS as i32 + 7) % ROWS as i32)
        .collect();
    idx.extend([-1, ROWS as i32, ROWS as i32 + 5, 0, ROWS as i32 - 1, -7]);
    let shape = [2usize, 3, idx.len() / 6];
    let device = MlxArray::from_bytes(
        &shape,
        DType::I32,
        &idx.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let a = rows.gather(&device).unwrap();
    let b = rows.gather_host(&idx, &shape).unwrap();
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        eval(&[x.clone(), y.clone()]).unwrap();
        assert_eq!(x.shape(), y.shape());
        assert_eq!(x.dtype(), y.dtype());
        let (x, y) = (x.astype(DType::F32).unwrap(), y.astype(DType::F32).unwrap());
        assert_eq!(x.to_vec_f32().unwrap(), y.to_vec_f32().unwrap());
    }
    assert!(
        rows.gather_host(&idx, &[5]).is_err(),
        "shape must match the row count"
    );
    drop(rows);
    let _ = std::fs::remove_dir_all(dir);
}
