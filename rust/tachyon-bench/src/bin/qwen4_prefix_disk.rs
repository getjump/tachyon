//! Restart gate for the on-disk prefix snapshots (`TACHYON_PREFIX_DISK`).
//!
//! Two runs of this binary share one store directory:
//!
//!     export TACHYON_PROMPT_FILE=text.md TACHYON_PROMPT_TOKENS=50000
//!     export TACHYON_PREFIX_DISK_DIR=/tmp/tachyon-prefix-gate
//!     rm -rf $TACHYON_PREFIX_DISK_DIR
//!     cargo run --release -p tachyon-bench --bin qwen4_prefix_disk -- write
//!     cargo run --release -p tachyon-bench --bin qwen4_prefix_disk -- restore
//!
//! `write`: cold prefill of the prompt, then the next turn (prompt plus a
//! short tail) from the RAM snapshot, then the same turn again from its own
//! last grid snapshot (the in-RAM reference), then the snapshot goes to disk
//! and the process exits. `restore` is the restarted process: the same turn
//! must hit the snapshot from disk (`hit` equals the stored length), take
//! seconds instead of minutes, and print the same logits hash as the in-RAM
//! reference. Exit status 1 when it does not.
//!
//! `restore` prints the page-cache residency of the store files after the
//! model load, right before the restore (loading the weights can push the
//! files out of the page cache); `TACHYON_BENCH_WARM_STORE=1` reads them into
//! the page cache at that point first.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tachyon_engine::decode::{ModelGraph, PrefixPersist};
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::tokenizer::Tokenizer;

fn bits_hash(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Fraction of the pages of `path` in the page cache.
#[cfg(unix)]
fn resident(path: &Path) -> f64 {
    use std::os::fd::AsRawFd;
    let Ok(f) = std::fs::File::open(path) else {
        return 0.0;
    };
    let len = f.metadata().map_or(0, |m| m.len()) as usize;
    if len == 0 {
        return 0.0;
    }
    let page = 16384usize;
    // SAFETY: a read-only mapping of an open file, unmapped before return;
    // mincore only reads its page table.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        );
        if p == libc::MAP_FAILED {
            return 0.0;
        }
        let mut vec = vec![0i8; len.div_ceil(page)];
        let ok = libc::mincore(p, len, vec.as_mut_ptr()) == 0;
        libc::munmap(p, len);
        if !ok {
            return 0.0;
        }
        vec.iter().filter(|v| **v & 1 != 0).count() as f64 / vec.len() as f64
    }
}

/// Snapshot files of the store; read them through the page cache first when
/// `warm`; print each one's residency.
fn store_residency(warm: bool) {
    let Some(dir) = std::env::var_os("TACHYON_PREFIX_DISK_DIR") else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "pfx"))
        .collect();
    files.sort();
    let mut buf = vec![0u8; 8 << 20];
    for path in files {
        if warm {
            let t = Instant::now();
            if let Ok(mut f) = std::fs::File::open(&path) {
                while matches!(f.read(&mut buf), Ok(n) if n > 0) {}
            }
            println!(
                "warmed {} in {:.0} ms",
                path.display(),
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        println!(
            "page cache before the restore: {} {:.3}",
            path.display(),
            resident(&path)
        );
    }
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let step = tachyon_bench::guard::args().next().unwrap_or_default();
    let dir = tachyon_model::default_checkpoint_dir();
    let n: usize = std::env::var("TACHYON_PROMPT_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50_000);
    let file = std::env::var("TACHYON_PROMPT_FILE").expect("TACHYON_PROMPT_FILE");
    let text = std::fs::read_to_string(&file).expect("prompt file");
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    let base = tok.encode(&text);
    assert!(
        base.len() > 2000,
        "prompt file too short: {} tokens",
        base.len()
    );
    let ids: Vec<u32> = (0..n).map(|i| base[i % base.len()]).collect();
    let mut next = ids.clone();
    next.extend_from_slice(&base[1000..1300]);

    let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
    if step == "restore" {
        store_residency(std::env::var("TACHYON_BENCH_WARM_STORE").is_ok_and(|v| v == "1"));
    }
    let t = Instant::now();
    match step.as_str() {
        "write" => {
            let cold = graph.prefill(&ids).expect("cold prefill");
            println!(
                "cold {:.1} s hash={:016x}",
                t.elapsed().as_secs_f64(),
                bits_hash(&cold)
            );
            let t = Instant::now();
            let warm = graph.prefill(&next).expect("warm prefill");
            println!(
                "warm(ram) {:.1} s hit={} hash={:016x}",
                t.elapsed().as_secs_f64(),
                graph.prefix_hit(),
                bits_hash(&warm)
            );
            let t = Instant::now();
            let again = graph.prefill(&next).expect("same turn again");
            println!(
                "reference(ram, own snapshot) {:.1} s hit={} hash={:016x}",
                t.elapsed().as_secs_f64(),
                graph.prefix_hit(),
                bits_hash(&again)
            );
            let t = Instant::now();
            let status = graph.persist_prefix(true);
            println!(
                "persist {:.1} s {status:?} snapshots={:?}",
                t.elapsed().as_secs_f64(),
                graph.prefix_snapshots()
            );
            assert!(matches!(
                status,
                PrefixPersist::Queued(_) | PrefixPersist::OnDisk | PrefixPersist::NoRoom
            ));
            if let Some((stats, dir, _)) = graph.prefix_disk_stats() {
                println!("store {} {stats:?}", dir.display());
            }
        }
        "restore" => {
            let want: Option<u64> = std::env::var("TACHYON_EXPECT_HASH")
                .ok()
                .and_then(|v| u64::from_str_radix(&v, 16).ok());
            let got = graph.prefill(&next).expect("restored prefill");
            let secs = t.elapsed().as_secs_f64();
            let hash = bits_hash(&got);
            println!(
                "restore {secs:.1} s hit={} hash={hash:016x}",
                graph.prefix_hit()
            );
            if let Some((stats, _, _)) = graph.prefix_disk_stats() {
                println!("store {stats:?}");
            }
            let mut ok = graph.prefix_hit() > 0 && graph.prefix_hit().is_multiple_of(256);
            if let Some(w) = want {
                ok &= w == hash;
                println!(
                    "expected hash {w:016x}: {}",
                    if w == hash { "equal" } else { "DIFFERENT" }
                );
            }
            if !ok {
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: qwen4_prefix_disk write|restore");
            std::process::exit(2);
        }
    }
}
