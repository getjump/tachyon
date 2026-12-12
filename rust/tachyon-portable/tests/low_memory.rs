//! The low-memory knobs change when weights arrive, never what a step
//! computes: logits are bit-identical with read-ahead off, with the default
//! read-ahead, and with the per-step weights copied into process memory. The
//! routing trace has the MLX expert cache's format.
//!
//! The knobs are environment variables read at load, so this file is its own
//! test binary with one test that sets them in order.

use std::path::PathBuf;

use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny")
}

const PROMPT: [u32; 6] = [3, 17, 5, 42, 8, 11];
const DECODE: usize = 6;

/// Prefill logits, then the logits of greedy decode steps.
fn run(graph: &mut PortableGraph) -> Vec<Vec<f32>> {
    let mut out = vec![graph.prefill(&PROMPT).unwrap()];
    for _ in 0..DECODE {
        let last = out.last().unwrap();
        let next = (0..last.len())
            .max_by(|&a, &b| last[a].total_cmp(&last[b]).then(b.cmp(&a)))
            .unwrap() as u32;
        out.push(graph.decode(next).unwrap());
    }
    out
}

fn set(key: &str, value: Option<&str>) {
    // SAFETY: the only test in this binary; no other thread reads the
    // environment while it changes.
    unsafe {
        match value {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}

#[test]
fn low_memory_knobs_keep_logits_bit_identical() {
    let trace = std::env::temp_dir().join(format!("tachyon-moe-trace-{}", std::process::id()));
    set("TACHYON_PORTABLE_PREFETCH", Some("0"));
    let plain = run(&mut PortableGraph::load(fixture(), "cpu").unwrap());

    set("TACHYON_PORTABLE_PREFETCH", None);
    set("TACHYON_MOE_TRACE", Some(trace.to_str().unwrap()));
    let mut graph = PortableGraph::load(fixture(), "cpu").unwrap();
    let ahead = run(&mut graph);
    let layers = graph.config().n_layers;
    let top_k = graph.config().top_k;
    drop(graph);
    set("TACHYON_MOE_TRACE", None);
    assert_eq!(ahead, plain, "read-ahead changed the logits");

    set("TACHYON_PORTABLE_RESIDENT", Some("1"));
    let resident = run(&mut PortableGraph::load(fixture(), "cpu").unwrap());
    set("TACHYON_PORTABLE_RESIDENT", None);
    assert_eq!(resident, plain, "resident weights changed the logits");

    let bytes = std::fs::read(&trace).unwrap();
    let _ = std::fs::remove_file(&trace);
    let body = bytes.strip_prefix(b"TQMOETR1").expect("trace magic");
    let word = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap()) as usize;
    let (mut at, mut steps) = (0, Vec::new());
    while at < body.len() {
        let (layer, rows, n) = (word(at), word(at + 4), word(at + 8));
        assert_eq!(n, rows * top_k, "layer {layer}: one id per row and choice");
        steps.push((layer, rows));
        at += 12 + 2 * n;
    }
    assert_eq!(at, body.len());
    let want: Vec<(usize, usize)> = std::iter::once(PROMPT.len())
        .chain(std::iter::repeat_n(1, DECODE))
        .flat_map(|rows| (0..layers).map(move |l| (l, rows)))
        .collect();
    assert_eq!(steps, want);
}
