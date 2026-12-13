//! Where the Qwen4 process memory goes: MLX allocator counters and the
//! process footprint after load, the canonical request and a long prompt.
//!
//!     cargo run --release -p tachyon-bench --bin qwen4_memory

use std::path::Path;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;

use tachyon_bench::footprint;

fn report(stage: &str) {
    let m = tachyon_mlx::memory();
    let (resident, phys) = footprint();
    let gb = |v: u64| v as f64 / 1e9;
    println!(
        "MEM {stage:<16} active={:6.2} cache={:6.2} peak={:6.2} footprint={:6.2} resident={:6.2} mapped={:6.2} GB",
        gb(m.active as u64),
        gb(m.cache as u64),
        gb(m.peak as u64),
        gb(phys),
        gb(resident),
        gb(tachyon_mlx::mapped_weight_bytes())
    );
}

fn golden(name: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("golden")).expect("ids")
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = tachyon_model::default_checkpoint_dir();
    let prompt = golden("prompt_ids.json");
    let tokens = golden("tokens128.json");

    report("start");
    let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
    report("load");

    let mut token = graph.prefill_token(&prompt).expect("prefill");
    report("prefill 34");
    for i in 1..128 {
        token = if i == 127 {
            graph.decode_token_last(token)
        } else {
            graph.decode_token(token)
        }
        .expect("decode");
    }
    report("decode 128");

    let ids: Vec<u32> = prompt.iter().chain(tokens.iter()).copied().collect();
    for n in [512usize, 2040] {
        let long: Vec<u32> = (0..n).map(|i| ids[i % ids.len()]).collect();
        let _ = graph.prefill_token(&long).expect("long prefill");
        report(&format!("prefill {n}"));
    }

    tachyon_mlx::memory_clear_cache();
    report("clear_cache");
}
