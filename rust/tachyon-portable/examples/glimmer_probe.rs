//! Greedy decode of a GGUF Muse Glimmer on the portable backend, with the
//! top logits of every step, for comparing against another runtime on the
//! same token ids.
//!
//! ```text
//! cargo run --release -p tachyon-portable --example glimmer_probe -- \
//!   MODEL.gguf neon-i8 "1,2,3" 16
//! ```
//!
//! Arguments: model path, backend, comma-separated prompt ids, decode steps.
//! One JSON object per step on stdout: the token, the five best token ids and
//! their logits, and the step time.

use std::time::Instant;

use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

fn top5(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(6);
    for (i, &l) in logits.iter().enumerate() {
        if best.len() < 5 || l > best[best.len() - 1].1 {
            best.push((i as u32, l));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            best.truncate(5);
        }
    }
    best
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, backend, ids, steps] = args.as_slice() else {
        return Err("usage: glimmer_probe MODEL BACKEND IDS STEPS".into());
    };
    let prompt: Vec<u32> = ids
        .split(',')
        .map(|t| t.trim().parse())
        .collect::<Result<_, _>>()?;
    let steps: usize = steps.parse()?;
    let t0 = Instant::now();
    let mut graph = PortableGraph::load(path, backend)?;
    eprintln!(
        "loaded in {:.1} s: {}",
        t0.elapsed().as_secs_f64(),
        graph.summary()
    );
    let t1 = Instant::now();
    let mut logits = graph.prefill(&prompt)?;
    eprintln!(
        "prefill {} tokens: {:.2} s",
        prompt.len(),
        t1.elapsed().as_secs_f64()
    );
    let mut ms = 0.0;
    for step in 0..steps {
        let top = top5(&logits);
        let list: Vec<String> = top.iter().map(|(t, l)| format!("[{t},{l:.4}]")).collect();
        println!(
            "{{\"step\":{step},\"token\":{},\"top\":[{}],\"ms\":{ms:.1}}}",
            top[0].0,
            list.join(",")
        );
        let t = Instant::now();
        logits = graph.decode(top[0].0)?;
        ms = t.elapsed().as_secs_f64() * 1e3;
    }
    Ok(())
}
