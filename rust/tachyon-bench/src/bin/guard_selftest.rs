//! Starts the shared bench guard and finishes at once: it loads no model.
//!
//! It is the smallest probe that goes through the same path as the real ones
//! (preflight, sampling, the result JSON, the exit status), so a host or a
//! test can check that path without a checkpoint:
//!
//!     cargo run -p tachyon-bench --bin guard_selftest -- --result-json out.json
//!
//! `--force` runs past a busy host as every probe does; the result JSON
//! records it.

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let guard = tachyon_bench::guard::start_with_plan(0);
    guard.note(
        "selftest",
        serde_json::json!({ "args": tachyon_bench::guard::args().collect::<Vec<_>>() }),
    );
}
