//! Memory of a long Muse Glimmer prefill by chunk size, without a drafter.
//!
//! ```text
//! TACHYON_GLIMMER_GGUF=<model.gguf> TACHYON_GLIMMER_PROMPT=<prompt.txt> \
//!   cargo run --release -p tachyon-bench --bin glimmer_prefill_mem
//! ```
//! Prints MLX active, cache and peak memory after each prefill, for chunks
//! of 1024, 512, 256 and 128 tokens (`shrink_prefill_chunk` halves it).

use std::path::PathBuf;
use std::time::Instant;

use tachyon_core::Error;
use tachyon_engine::glimmer::GlimmerGraph;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::tokenizer::Tokenizer;

fn main() -> Result<(), Error> {
    let gguf =
        PathBuf::from(std::env::var_os("TACHYON_GLIMMER_GGUF").expect("TACHYON_GLIMMER_GGUF"));
    let text = std::fs::read_to_string(
        std::env::var_os("TACHYON_GLIMMER_PROMPT").expect("TACHYON_GLIMMER_PROMPT"),
    )
    .map_err(|e| Error::Io(e.to_string()))?;
    let tokenizer = Tokenizer::from_file(gguf.with_file_name("tokenizer.json"))?;
    let mut graph = GlimmerGraph::load(&gguf)?;
    let mut prompt = vec![graph.config().bos];
    prompt.extend(tokenizer.encode(&text));
    let gb = |b: usize| b as f64 / 1e9;
    let m = tachyon_mlx::memory();
    println!(
        "loaded: active {:.2} cache {:.2} GB",
        gb(m.active),
        gb(m.cache)
    );
    for _ in 0..4 {
        graph.reset();
        tachyon_mlx::memory_clear_cache();
        tachyon_mlx::memory_reset_peak();
        let t = Instant::now();
        graph.prefill_token(&prompt)?;
        let m = tachyon_mlx::memory();
        println!(
            "chunk {:5}, {} tokens: {:.1}s, active {:.2} cache {:.2} peak {:.2} GB",
            graph.prefill_chunk(),
            prompt.len(),
            t.elapsed().as_secs_f64(),
            gb(m.active),
            gb(m.cache),
            gb(m.peak)
        );
        if !graph.shrink_prefill_chunk() {
            break;
        }
        let c = graph.prefill_chunk();
        if c > 512 {
            graph.shrink_prefill_chunk();
        }
    }
    Ok(())
}
