//! The real Qwen4-35B-A3B checkpoint against the Python reference's golden
//! last-position logits (the same golden the MLX backend matches to 1e-3).
//!
//! Opt-in: `TACHYON_RUN_QWEN4=1`, checkpoint at `TACHYON_QWEN4_DIR` (default
//! `~/.cache/qwen4-35b`), device from `TACHYON_TORCH_DEVICE`. Takes the
//! machine-wide model lock (`ModelLock`) and skips, reporting PENDING, when
//! another process holds it. The test is `#[ignore]`d, so run it with:
//! `TACHYON_RUN_QWEN4=1 cargo test -p tachyon-torch --test qwen4_golden --
//! --ignored`.
//!
//! Bound: the golden is bf16 MLX on Metal; this backend rounds in another
//! order (int4 tinygemm, unfused GDN, SDPA). The reference's own non-fused ops
//! path is 2.06 away from the golden at its worst logit (see
//! `tachyon-model/src/qwen4/tests.rs`), so a second bf16 implementation is
//! expected at that scale, not at 1e-3. Required: the same argmax, the
//! golden's top 5 inside our top 10, and max |dlogit| <= MAX_ABS = 1.5 x 2.06.
//! The golden's logits span [-9.75, 7.31] with a top-1 gap of 1.59.

use std::path::{Path, PathBuf};

use tachyon_torch::{Device, ModelLock, TorchGraph};

const PROMPT_IDS: [u32; 8] = [248045, 8678, 198, 24342, 286, 4879, 369, 716];
const MAX_ABS: f32 = 3.1;

fn checkpoint_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/qwen4-35b")
        });
    dir.join("config.json").is_file().then_some(dir)
}

fn golden() -> Option<Vec<f32>> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bench = manifest.join("../tachyon-bench/golden/qwen4_8tok_last.f32");
    let local = manifest.join("../tachyon-model/src/qwen4/golden/qwen4_8tok_last.f32");
    let path = if bench.is_file() { bench } else { local };
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    )
}

fn top(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    idx.truncate(k);
    idx
}

#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn qwen4_last_logits_match_golden() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 torch golden: set TACHYON_RUN_QWEN4=1 to load the 32 GB checkpoint");
        return;
    }
    if !tachyon_torch::linked() {
        eprintln!("qwen4 torch golden: SKIP, built without libtorch");
        return;
    }
    let (Some(dir), Some(golden)) = (checkpoint_dir(), golden()) else {
        eprintln!("qwen4 torch golden: SKIP, checkpoint or golden absent");
        return;
    };
    let Some(_lock) = ModelLock::try_acquire().expect("model lock") else {
        eprintln!("qwen4 torch golden: PENDING, the model lock is held by another process");
        return;
    };
    let device = Device::from_env().expect("TACHYON_TORCH_DEVICE");
    let t0 = std::time::Instant::now();
    let mut graph = TorchGraph::load(&dir, device).expect("load Qwen4 checkpoint");
    eprintln!(
        "loaded in {:.1} s: {}",
        t0.elapsed().as_secs_f64(),
        graph.model().summary()
    );

    let got = graph.prefill(&PROMPT_IDS).expect("prefill 8 tokens");
    assert_eq!(got.len(), golden.len(), "vocabulary");
    let (mut worst, mut at, mut sum) = (0.0f32, 0usize, 0.0f64);
    for (i, (a, b)) in got.iter().zip(&golden).enumerate() {
        let d = (a - b).abs();
        sum += d as f64;
        if d > worst {
            worst = d;
            at = i;
        }
    }
    let (ours, theirs) = (top(&got, 10), top(&golden, 5));
    eprintln!(
        "qwen4 torch golden ({device}): max|d| {worst:.4} at {at} ({} vs {}), mean|d| {:.5}, \
         top5 golden {theirs:?}, top10 ours {ours:?}",
        got[at],
        golden[at],
        sum / got.len() as f64
    );
    assert_eq!(ours[0], theirs[0], "greedy token");
    for t in &theirs {
        assert!(
            ours.contains(t),
            "golden top-5 token {t} outside our top 10"
        );
    }
    assert!(worst <= MAX_ABS, "max |dlogit| {worst} > {MAX_ABS}");

    // A few greedy steps run without errors and stay in the vocabulary.
    let mut token = ours[0] as u32;
    for _ in 0..4 {
        token = graph.decode_token(token).expect("decode");
        assert!((token as usize) < golden.len());
    }
}
