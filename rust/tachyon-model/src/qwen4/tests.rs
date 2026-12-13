//! Parity against the Python reference.
//!
//! The golden is the reference `fp32`-stored logits for the first eight ids of
//! the 34-token chat prompt; `rust/tachyon-bench/golden/` wins when it has
//! one, otherwise the copy under `src/qwen4/golden/` is used.

use std::path::{Path, PathBuf};

use super::model::Model;

/// First 8 ids of the chat prompt (`tok.encode_chat_prompt(USER)`).
const PROMPT_IDS: [u32; 8] = [248045, 8678, 198, 24342, 286, 4879, 369, 716];

/// Serializes the opt-in 32 GB tests: Rust runs tests in parallel threads by
/// default, and two resident checkpoints exhaust macOS' compressor.
fn model_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn checkpoint_dir() -> Option<PathBuf> {
    let dir = crate::default_checkpoint_dir();
    (dir.join("model.safetensors.index.json").is_file()).then_some(dir)
}

fn golden_logits() -> Option<Vec<f32>> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bench = manifest.join("../tachyon-bench/golden/qwen4_8tok_last.f32");
    let local = manifest.join("src/qwen4/golden/qwen4_8tok_last.f32");
    let path = if bench.is_file() { bench } else { local };
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn max_abs_diff(got: &[f32], want: &[f32]) -> (f32, usize) {
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let d = (a - b).abs();
        if d > worst {
            worst = d;
            at = i;
        }
    }
    (worst, at)
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, v) in values.iter().enumerate() {
        if v > &values[best] {
            best = i;
        }
    }
    best
}

#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn eight_token_logits_match_python() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 parity: set TACHYON_RUN_QWEN4=1 to load the 32 GB checkpoint");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 parity: checkpoint absent, skipped");
        return;
    };
    let Some(golden) = golden_logits() else {
        eprintln!("qwen4 parity: golden absent, skipped");
        return;
    };

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let logits = model.forward(&PROMPT_IDS).expect("forward 8 tokens");
    let all = logits.to_vec_f32().expect("logits to f32");
    let vocab = model.cfg.vocab;
    assert_eq!(all.len() % vocab, 0, "logits shape");
    let got = &all[all.len() - vocab..];
    assert_eq!(got.len(), golden.len(), "last-position logits length");

    let (worst, at) = max_abs_diff(got, &golden);
    eprintln!(
        "qwen4 parity: max abs {worst:.6} at {at}; argmax {} (golden {})",
        argmax(got),
        argmax(&golden)
    );
    assert_eq!(
        argmax(got),
        argmax(&golden),
        "greedy token from the last-position logits"
    );
    // Measured: 0.000000 on every row after the softplus dtype fix and the
    // GDN fma replay; the reference's own ops path (no fma) is 2.06 away, so
    // this pins the kernel path, not a tolerance chosen to fit.
    assert!(worst <= 1e-3, "logit drift {worst:.6}");
}

/// Per-layer hidden states against a Python capture (`QWEN4_LAYERS_DIR`), left at
/// the layer that first drifts. Debug aid, skipped without a capture.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn hidden_states_match_python_capture() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 layer parity: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 layer parity: checkpoint absent, skipped");
        return;
    };
    let capture = std::env::var_os("QWEN4_LAYERS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qwen4_layers"));
    let first = capture.join("layer0.out.f32");
    if !first.is_file() {
        eprintln!(
            "qwen4 layer parity: no capture at {}, skipped",
            capture.display()
        );
        return;
    }

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let (_, states) = model
        .forward_with_hidden(&PROMPT_IDS)
        .expect("forward 8 tokens");

    for (index, state) in states.iter().enumerate() {
        let path = capture.join(format!("layer{index}.out.f32"));
        let bytes = std::fs::read(&path).expect("layer capture");
        let want: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let got = state.to_vec_f32().expect("hidden to f32");
        assert_eq!(got.len(), want.len(), "layer {index} shape");
        let (worst, at) = max_abs_diff(&got, &want);
        eprintln!("layer {index}: max abs {worst:.6} at {at}");
        assert!(worst <= 1e-3, "layer {index} drift {worst:.6} at {at}");
    }
}

/// GDN-only parity at layer 0 on the Python capture's exact input.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn layer0_gdn_matches_python_on_captured_input() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 gdn: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 gdn: checkpoint absent, skipped");
        return;
    };
    let cap = std::env::var_os("QWEN4_STAGES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qwen4_stages"));
    let read = |name: &str| -> Vec<f32> {
        std::fs::read(cap.join(name))
            .expect("stage capture")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    if !cap.join("l0_attn_in.f32").is_file() {
        eprintln!("qwen4 gdn: no capture at {}, skipped", cap.display());
        return;
    }
    let input = read("l0_attn_in.f32");
    let want = read("l0_attn_out.f32");
    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let x = tachyon_mlx::MlxArray::from_f32(&[1, 8, 2048], &input)
        .expect("input")
        .astype(tachyon_core::DType::BF16)
        .expect("bf16");
    let got = model
        .mixer_output(0, &x, 1, 8)
        .expect("gdn")
        .to_vec_f32()
        .unwrap();
    assert_eq!(got.len(), want.len());
    let (worst, at) = max_abs_diff(&got, &want);
    eprintln!("layer0 gdn: max abs {worst:.6} at {at}");
    assert!(worst <= 1e-3, "layer0 gdn drift {worst:.6} at {at}");
}

/// MoE-only parity at layer 0 on the Python capture's exact input.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn layer0_moe_matches_python_on_captured_input() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 moe: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 moe: checkpoint absent, skipped");
        return;
    };
    let cap = std::env::var_os("QWEN4_STAGES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qwen4_stages"));
    let read = |name: &str| -> Vec<f32> {
        std::fs::read(cap.join(name))
            .expect("stage capture")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    if !cap.join("l0_mlp_in.f32").is_file() {
        eprintln!("qwen4 moe: no capture at {}, skipped", cap.display());
        return;
    }
    let input = read("l0_mlp_in.f32");
    let want = read("l0_mlp_out.f32");
    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let x = tachyon_mlx::MlxArray::from_f32(&[1, 8, 2048], &input)
        .expect("input")
        .astype(tachyon_core::DType::BF16)
        .expect("bf16");
    let got = model
        .mlp_output(0, &x, 1, 8)
        .expect("moe")
        .to_vec_f32()
        .unwrap();
    assert_eq!(got.len(), want.len());
    let (worst, at) = max_abs_diff(&got, &want);
    eprintln!("layer0 moe: max abs {worst:.6} at {at}");
    assert!(worst <= 1e-3, "layer0 moe drift {worst:.6} at {at}");
}

/// Layer-0 sublayer parity; needs `QWEN4_STAGES_DIR` with `l0_attn.f32` and
/// `l0_mlp.f32` from the Python capture.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn layer0_stages_match_python_capture() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 stages: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 stages: checkpoint absent, skipped");
        return;
    };
    let cap = std::env::var_os("QWEN4_STAGES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qwen4_stages"));
    let read = |name: &str| -> Vec<f32> {
        std::fs::read(cap.join(name))
            .expect("stage capture")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    if !cap.join("l0_attn.f32").is_file() {
        eprintln!("qwen4 stages: no capture at {}, skipped", cap.display());
        return;
    }
    let want_attn = read("l0_attn.f32");
    let want_mlp = read("l0_mlp.f32");

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let h = model.embed_input(&PROMPT_IDS).expect("embed+hyper");
    let (got_attn, got_mlp) = model
        .layer_stages(0, &h, &PROMPT_IDS, 1, PROMPT_IDS.len())
        .expect("layer 0 stages");

    for (name, got, want) in [
        ("attention", got_attn.to_vec_f32().unwrap(), &want_attn),
        ("mlp", got_mlp.to_vec_f32().unwrap(), &want_mlp),
    ] {
        assert_eq!(got.len(), want.len(), "{name} length");
        let (worst, at) = max_abs_diff(&got, want);
        eprintln!("layer0 {name}: max abs {worst:.6} at {at}");
        assert!(worst <= 1e-3, "layer0 {name} drift {worst:.6} at {at}");
    }
}

/// Teacher-forced greedy parity: the first eight generated ids must match the
/// Python `tokens128` capture, starting from the full 34-id chat prompt.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn first_generated_tokens_match_python() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 greedy: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 greedy: checkpoint absent, skipped");
        return;
    };
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden");
    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("prompt_ids.json")).expect("prompt_ids"))
            .expect("prompt json");
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("tokens128.json")).expect("tokens"))
            .expect("tokens json");

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let mut ids = prompt;
    for step in 0..8 {
        let logits = model.forward(&ids).expect("forward");
        let all = logits.to_vec_f32().expect("logits");
        let last = &all[all.len() - model.cfg.vocab..];
        let got = argmax(last) as u32;
        eprintln!(
            "greedy step {step}: got {got}, want {} (max logit {:.3})",
            tokens[step], last[got as usize]
        );
        assert_eq!(got, tokens[step], "greedy step {step}");
        ids.push(got);
    }
}

fn read_f32(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// One load, every parity surface: per-layer hidden states against both Python
/// paths, all eight logit rows, and the greedy token gate.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn parity_report() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 report: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 report: checkpoint absent, skipped");
        return;
    };
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden");
    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");

    let (logits, states) = model
        .forward_with_hidden(&PROMPT_IDS)
        .expect("forward 8 tokens");
    let vocab = model.cfg.vocab;
    let all = logits.to_vec_f32().expect("logits");
    assert_eq!(all.len(), PROMPT_IDS.len() * vocab);

    let golden_rows = read_f32(&golden.join("logits8.f32")).expect("logits8.f32");
    for row in 0..PROMPT_IDS.len() {
        let got = &all[row * vocab..(row + 1) * vocab];
        let want = &golden_rows[row * vocab..(row + 1) * vocab];
        let (worst, at) = max_abs_diff(got, want);
        eprintln!(
            "logits row {row}: max abs {worst:.6} at {at}; argmax {} (golden {})",
            argmax(got),
            argmax(want)
        );
        assert_eq!(argmax(got), argmax(want), "row {row} argmax");
        assert!(worst <= 1e-3, "row {row} drift {worst:.6}");
    }

    for (index, state) in states.iter().enumerate() {
        let got = state.to_vec_f32().expect("hidden to f32");
        for (label, capture) in [
            ("kernel", PathBuf::from("/tmp/qwen4_layers")),
            ("ops", PathBuf::from("/tmp/qwen4_layers_ops")),
        ] {
            let path = capture.join(format!("layer{index}.out.f32"));
            let Some(want) = read_f32(&path) else {
                continue;
            };
            let (worst, at) = max_abs_diff(&got, &want);
            eprintln!("layer {index:2} vs {label:6}: max abs {worst:.6} at {at}");
            if label == "kernel" {
                assert!(worst <= 1e-3, "layer {index} vs kernel drift {worst:.6}");
            }
        }
    }

    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("prompt_ids.json")).expect("prompt_ids"))
            .expect("prompt json");
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("tokens128.json")).expect("tokens"))
            .expect("tokens json");
    let mut ids = prompt;
    for step in 0..8 {
        let out = model
            .forward(&ids)
            .expect("forward")
            .to_vec_f32()
            .expect("logits");
        let last = &out[out.len() - vocab..];
        let got = argmax(last) as u32;
        let want = tokens[step];
        let margin = {
            let mut second = f32::MIN;
            for (i, &v) in last.iter().enumerate() {
                if i != got as usize && v > second {
                    second = v;
                }
            }
            last[got as usize] - second
        };
        eprintln!("greedy step {step}: got {got} want {want} margin {margin:.6}");
        assert_eq!(got, want, "greedy step {step}");
        ids.push(got);
    }
}

/// `ops::fma32` must reproduce the fused multiply-add the reference's Metal GDN
/// kernel compiles `acc += x*y` into: one rounding, not `fl(fl(x*y) + z)`.
#[test]
fn fma32_matches_hardware_fma() {
    let mut seed: u32 = 0x9E37_79B9;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32 - 0.5) * 16.0
    };
    let n = 4096;
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let mut c = Vec::with_capacity(n);
    for _ in 0..n {
        a.push(next());
        b.push(next());
        c.push(next());
    }
    let x = tachyon_mlx::MlxArray::from_f32(&[n], &a).expect("a");
    let y = tachyon_mlx::MlxArray::from_f32(&[n], &b).expect("b");
    let z = tachyon_mlx::MlxArray::from_f32(&[n], &c).expect("c");
    let got = super::ops::fma32(&x, &y, &z)
        .expect("fma")
        .to_vec_f32()
        .expect("to f32");
    for i in 0..n {
        let want = a[i].mul_add(b[i], c[i]);
        assert_eq!(
            got[i].to_bits(),
            want.to_bits(),
            "fma32[{i}] = {} != {}",
            got[i],
            want
        );
    }
}

/// `ops::fma_dot` must reduce like the reference's GDN kernel: 32 contiguous
/// 4-element fma chains, then an adjacent-pair tree (not a half-split tree).
#[test]
fn fma_dot_matches_kernel_reduction() {
    let dk = 128usize;
    let rows: Vec<f32> = (0..dk)
        .map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.25)
        .collect();
    let k: Vec<f32> = (0..dk)
        .map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.5)
        .collect();
    let mut partial = vec![0f32; dk / 4];
    for (g, slot) in partial.iter_mut().enumerate() {
        let mut acc = 0f32;
        for i in 0..4 {
            acc = rows[g * 4 + i].mul_add(k[g * 4 + i], acc);
        }
        *slot = acc;
    }
    let mut want = partial;
    while want.len() > 1 {
        want = want.chunks(2).map(|pair| pair[0] + pair[1]).collect();
    }
    let got = super::ops::fma_dot(
        &tachyon_mlx::MlxArray::from_f32(&[2, dk], &[rows.clone(), rows].concat()).expect("rows"),
        &tachyon_mlx::MlxArray::from_f32(&[1, dk], &k).expect("k"),
    )
    .expect("fma_dot")
    .to_vec_f32()
    .expect("to f32");
    assert_eq!(got.len(), 2);
    for value in &got {
        assert_eq!(value.to_bits(), want[0].to_bits(), "fma_dot = {value}");
    }
}

/// Cached-decode differential.
///
/// 1. A cache prefill must be exactly the dense prefill (fresh cache states are
///    the zeros the prefill slice already uses).
/// 2. One incremental step must match the dense prefill of `N + 1` at the last
///    position (the cache adds no new arithmetic, only a different SDPA row
///    count).
/// 3. Teacher-forced through the Python cached run's known divergence point
///    (requested token 19: Python cached decode picks 11, dense prefill 7873),
///    the cached path must reproduce the cached token.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn cached_step_matches_dense_prefill_and_python_cache() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 cached: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 cached: checkpoint absent, skipped");
        return;
    };
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden");
    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("prompt_ids.json")).expect("prompt_ids"))
            .expect("prompt json");
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("tokens128.json")).expect("tokens"))
            .expect("tokens json");

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let vocab = model.cfg.vocab;

    // 1. Cache prefill vs dense prefill.
    let mut cache = model.new_cache();
    let cached = model
        .forward_cached(&mut cache, &prompt)
        .expect("cached prefill")
        .to_vec_f32()
        .expect("logits");
    let dense = model
        .forward(&prompt)
        .expect("dense prefill")
        .to_vec_f32()
        .expect("logits");
    let cached_last = &cached[cached.len() - vocab..];
    let dense_last = &dense[dense.len() - vocab..];
    let (worst, at) = max_abs_diff(cached_last, dense_last);
    eprintln!("cached prefill vs dense: max abs {worst:.6} at {at}");
    assert_eq!(worst, 0.0, "cache prefill must equal dense prefill");

    // 2. One incremental step vs dense prefill of N + 1.
    let first = tokens[0];
    let logits = model
        .forward_cached(&mut cache, &[first])
        .expect("cached step")
        .to_vec_f32()
        .expect("logits");
    let step_last = &logits[logits.len() - vocab..];
    let mut ids = prompt.clone();
    ids.push(first);
    let full = model
        .forward(&ids)
        .expect("dense prefill N+1")
        .to_vec_f32()
        .expect("logits");
    let full_last = &full[full.len() - vocab..];
    let (worst, at) = max_abs_diff(step_last, full_last);
    eprintln!(
        "cached step vs dense len {}: max abs {worst:.6} at {at}; argmax {} vs {}",
        ids.len(),
        argmax(step_last),
        argmax(full_last)
    );
    assert_eq!(argmax(step_last), argmax(full_last), "cached step argmax");
    // Not bit-exact: the incremental step runs SDPA with a 1-row query while
    // the dense path runs 35 rows, so the fused kernel reduces the same keys in
    // a different order (measured 0.1875, one bf16 ulp). The cached reference
    // itself differs from the dense prefill at token 19; the argmax is the gate.
    assert!(worst <= 1.0, "cached step drift {worst:.6}");

    // 3. Teacher-forced cached path through token 19, using the same prompt
    // split as `generate_step`: all but the last prompt token, then the last
    // one as a 1-token step (the cached golden was captured that way).
    let mut cache = model.new_cache();
    let split = prompt.len() - 1;
    model
        .forward_cached(&mut cache, &prompt[..split])
        .expect("cached prefill");
    let prefill = model
        .forward_cached(&mut cache, &prompt[split..])
        .expect("cached last prompt token")
        .to_vec_f32()
        .expect("logits");
    let mut ours: Vec<Vec<f32>> = vec![prefill[prefill.len() - vocab..].to_vec()];
    for (index, &token) in tokens.iter().enumerate().take(19) {
        let logits = model
            .forward_cached(&mut cache, &[token])
            .expect("cached step")
            .to_vec_f32()
            .expect("logits");
        let row = &logits[logits.len() - vocab..];
        let got = argmax(row) as u32;
        let want = tokens[index + 1];
        let margin = {
            let mut second = f32::MIN;
            for (i, &v) in row.iter().enumerate() {
                if i != got as usize && v > second {
                    second = v;
                }
            }
            row[got as usize] - second
        };
        eprintln!("cached greedy step {index}: got {got}, want {want}, margin {margin:.6}");
        assert_eq!(got, want, "cached greedy step {index}");
        ours.push(row.to_vec());
    }

    // 4. Optional: the Python cached logits captured from the same
    //    `generate_step`-style run (`QWEN4_CACHED_DIR`).
    let cap = std::env::var_os("QWEN4_CACHED_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qwen4_cache"));
    let Ok(bytes) = std::fs::read(cap.join("python_cached_steps.f32")) else {
        eprintln!("cached python capture absent at {}, skipped", cap.display());
        return;
    };
    let want: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let rows = want.len() / vocab;
    assert_eq!(rows, ours.len(), "capture row count");
    for (index, got) in ours.iter().enumerate() {
        let row = &want[index * vocab..(index + 1) * vocab];
        let (worst, at) = max_abs_diff(got, row);
        eprintln!(
            "cached row {index} vs python: max abs {worst:.6} at {at}; argmax {} vs {}",
            argmax(got),
            argmax(row)
        );
        assert_eq!(argmax(got), argmax(row), "cached row {index} argmax");
        assert!(worst <= 1e-3, "cached row {index} drift {worst:.6}");
    }
}

/// The fused decode step against the op-by-op step on one loaded model:
/// teacher-forced over the golden continuation, every logit bit for bit.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn fused_decode_matches_ops_decode() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 fused: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 fused: checkpoint absent, skipped");
        return;
    };
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden");
    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("prompt_ids.json")).expect("prompt_ids"))
            .expect("prompt json");
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("tokens128.json")).expect("tokens"))
            .expect("tokens json");

    let _guard = model_guard();
    let mut model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    assert!(
        model.fused,
        "fused decode is not enabled for this checkpoint"
    );
    let split = prompt.len() - 1;
    let mut steps: Vec<&[u32]> = vec![&prompt[split..]];
    steps.extend(tokens.chunks(1));

    let mut want: Vec<Vec<u32>> = Vec::with_capacity(steps.len());
    for fused in [false, true] {
        model.fused = fused;
        let mut cache = model.new_cache();
        model
            .forward_cached(&mut cache, &prompt[..split])
            .expect("cached prefill");
        for (index, step) in steps.iter().enumerate() {
            let bits: Vec<u32> = model
                .forward_cached(&mut cache, step)
                .expect("cached step")
                .to_vec_f32()
                .expect("logits")
                .into_iter()
                .map(f32::to_bits)
                .collect();
            if !fused {
                want.push(bits);
                continue;
            }
            let differ = bits
                .iter()
                .zip(&want[index])
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differ, 0, "fused step {index}: {differ} logits differ");
        }
    }
    eprintln!("fused decode: {} steps bit-identical", steps.len());
}

/// Steps fed the previous step's device argmax, each submitted before the one
/// before it is read back, against host-token steps: every logit bit for bit.
#[test]
#[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
fn device_token_steps_match_host_steps() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 device steps: set TACHYON_RUN_QWEN4=1");
        return;
    }
    let Some(dir) = checkpoint_dir() else {
        eprintln!("qwen4 device steps: checkpoint absent, skipped");
        return;
    };
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden");
    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("prompt_ids.json")).expect("prompt_ids"))
            .expect("prompt json");
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(golden.join("tokens128.json")).expect("tokens"))
            .expect("tokens json");

    let _guard = model_guard();
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    assert!(
        model.device_step_supported(),
        "device-token steps are not available"
    );
    let split = prompt.len() - 1;
    let bits = |logits: &tachyon_mlx::MlxArray| -> Vec<u32> {
        logits
            .to_vec_f32()
            .expect("logits")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };

    let mut cache = model.new_cache();
    model
        .forward_cached(&mut cache, &prompt[..split])
        .expect("cached prefill");
    let mut want = vec![bits(
        &model
            .forward_cached(&mut cache, &prompt[split..])
            .expect("first step"),
    )];
    for token in tokens.chunks(1) {
        want.push(bits(
            &model.forward_cached(&mut cache, token).expect("host step"),
        ));
    }

    let mut cache = model.new_cache();
    model
        .forward_cached(&mut cache, &prompt[..split])
        .expect("cached prefill");
    let logits = model
        .forward_cached(&mut cache, &prompt[split..])
        .expect("first step");
    let idx = logits.argmax().expect("argmax");
    tachyon_mlx::async_eval(&[&logits, &idx]).expect("submit");
    let mut pending = (logits, idx);
    for index in 1..want.len() {
        let logits = model
            .step_device(&mut cache, &pending.1)
            .expect("device step");
        let idx = logits.argmax().expect("argmax");
        tachyon_mlx::async_eval(&[&logits, &idx]).expect("submit");
        let (before, before_idx) = std::mem::replace(&mut pending, (logits, idx));
        let token = before_idx.item_i32().expect("token") as u32;
        assert_eq!(token, tokens[index - 1], "step {} token", index - 1);
        cache.resolve_lazy(token);
        let differ = bits(&before)
            .iter()
            .zip(&want[index - 1])
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differ,
            0,
            "device step {}: {differ} logits differ",
            index - 1
        );
    }
    let differ = bits(&pending.0)
        .iter()
        .zip(want.last().expect("steps"))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differ, 0, "last device step: {differ} logits differ");
    eprintln!("device-token decode: {} steps bit-identical", want.len());
}
