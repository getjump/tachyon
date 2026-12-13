//! One-time aligned sidecar for `TACHYON_WEIGHTS_MMAP=1`.
//!
//!     TACHYON_WEIGHTS_ALIGNED=/path/to/sidecar \
//!       cargo run --release -p tachyon-bench --bin qwen4_prepare_aligned
//!
//! Copies every large tensor whose shard address is not a multiple of its
//! dtype size into `aligned.bin` at 16 KiB-aligned offsets (see
//! `tachyon_model::load::aligned`). The shards are only read.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_model::load::{SanitizeOptions, aligned, load_dir, sanitize};
use tachyon_model::qwen4::weights::Loader;

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = tachyon_model::default_checkpoint_dir();
    let Some(out) = std::env::var_os("TACHYON_WEIGHTS_ALIGNED").map(PathBuf::from) else {
        eprintln!("set TACHYON_WEIGHTS_ALIGNED to the sidecar directory to write");
        std::process::exit(2);
    };
    let store = load_dir(&dir).expect("checkpoint");
    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
    let loader = Loader::new(&store, &map);
    let wanted = loader.misaligned_segments();
    let total: u64 = wanted.iter().map(|w| w.2).sum();
    eprintln!(
        "{} tensors, {:.2} GB misaligned in {}",
        wanted.len(),
        total as f64 / 1e9,
        dir.display()
    );
    let t = Instant::now();
    let report = aligned::prepare(&store, &wanted, &out).expect("prepare");
    println!(
        "sidecar {}: {} entries, {:.2} GB payload, {:.2} GB file, {:.1} s",
        out.display(),
        report.entries,
        report.bytes as f64 / 1e9,
        report.data_len as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );
}
