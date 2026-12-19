//! Opt-in checks on the real checkpoint (`TACHYON_RUN_GLIMMER=1`,
//! `TACHYON_GLIMMER_DIR` naming the GGUF or its directory, one model process
//! at a time):
//!
//! `cargo test -p tachyon-model --release --lib real_ -- --ignored
//! --test-threads=1 --nocapture`
//!
//! `TACHYON_GLIMMER_REF` names a directory with `ref_short.json` and
//! `ref_long.json` (prompt token ids, and the greedy tokens with top
//! log-probabilities that llama.cpp produced for them);
//! `TACHYON_GLIMMER_PRECISIONS` is a comma list of `f32`, `f32a16` (f32
//! activations, f16 scales), `bf16`, `f16`, `bf16r32` (bf16 with an f32
//! residual).

use std::path::PathBuf;

use serde_json::Value;

use super::tests::{host, max_diff};
use super::*;

fn enabled() -> Option<PathBuf> {
    if std::env::var_os("TACHYON_RUN_GLIMMER").is_none() {
        eprintln!("skipped: TACHYON_RUN_GLIMMER is not set");
        return None;
    }
    Some(PathBuf::from(
        std::env::var_os("TACHYON_GLIMMER_DIR").expect("TACHYON_GLIMMER_DIR"),
    ))
}

fn precision(name: &str) -> Precision {
    match name {
        "f32" => Precision::uniform(DType::F32),
        "f32a16" => Precision {
            activations: DType::F32,
            residual: DType::F32,
            affine: DType::F16,
            kv: DType::F16,
        },
        "bf16" => Precision::uniform(DType::BF16),
        "f16" => Precision::uniform(DType::F16),
        "bf16r32" => Precision {
            residual: DType::F32,
            ..Precision::uniform(DType::BF16)
        },
        "f16r32" => Precision {
            residual: DType::F32,
            ..Precision::uniform(DType::F16)
        },
        other => panic!("unknown precision {other}"),
    }
}

fn precisions() -> Vec<String> {
    std::env::var("TACHYON_GLIMMER_PRECISIONS")
        .unwrap_or_else(|_| "bf16".into())
        .split(',')
        .map(str::to_owned)
        .collect()
}

struct Reference {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    /// Per generated token: the top log-probabilities `(id, logprob)`.
    top: Vec<Vec<(u32, f32)>>,
}

fn reference(name: &str) -> Reference {
    let dir = PathBuf::from(std::env::var_os("TACHYON_GLIMMER_REF").expect("TACHYON_GLIMMER_REF"));
    let v: Value =
        serde_json::from_slice(&std::fs::read(dir.join(format!("ref_{name}.json"))).unwrap())
            .unwrap();
    let ids = |x: &Value| -> Vec<u32> {
        x.as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect()
    };
    let top = v["probs"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .map(|r| {
                    let list = r.get("top_logprobs").or_else(|| r.get("probs")).unwrap();
                    list.as_array()
                        .unwrap()
                        .iter()
                        .map(|e| {
                            let lp = e
                                .get("logprob")
                                .or_else(|| e.get("prob"))
                                .and_then(Value::as_f64)
                                .unwrap() as f32;
                            (e["id"].as_u64().unwrap() as u32, lp)
                        })
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default();
    Reference {
        prompt: ids(&v["prompt"]),
        tokens: ids(&v["tokens"]),
        top,
    }
}

fn top2(row: &[f32]) -> (usize, usize, f32) {
    let mut a = (0usize, f32::MIN);
    let mut b = (0usize, f32::MIN);
    for (i, &x) in row.iter().enumerate() {
        if x > a.1 {
            b = a;
            a = (i, x);
        } else if x > b.1 {
            b = (i, x);
        }
    }
    (a.0, b.0, a.1 - b.1)
}

fn load(path: &Path, name: &str) -> Model {
    let t = std::time::Instant::now();
    tachyon_mlx::memory_reset_peak();
    let m = Model::load_with(path, precision(name)).unwrap();
    let mem = tachyon_mlx::memory();
    eprintln!(
        "[{name}] loaded in {:.1}s, weights {:.2} GB, active {:.2} GB, peak {:.2} GB",
        t.elapsed().as_secs_f64(),
        m.weight_bytes() as f64 / 1e9,
        mem.active as f64 / 1e9,
        mem.peak as f64 / 1e9
    );
    m
}

/// Teacher-forced: the model sees the prompt and llama.cpp's greedy tokens;
/// row `i` of the tail predicts token `i`.
fn tail_logits(m: &Model, r: &Reference) -> Vec<Vec<f32>> {
    let mut ids = r.prompt.clone();
    ids.extend(&r.tokens[..r.tokens.len() - 1]);
    let mut cache = m.new_cache();
    let n = r.tokens.len();
    let head = ids.len() - n;
    m.extend(&ids[..head], &mut cache).unwrap();
    let (h, _) = m.forward(&ids[head..], &mut cache, &[]).unwrap();
    let logits = host(&m.head(&h).unwrap());
    let vocab = m.cfg.vocab;
    // Row 0 of the tail is the last prompt token: it predicts token 0.
    logits.chunks(vocab).map(<[f32]>::to_vec).collect()
}

/// Compare the model's greedy picks with llama.cpp's; every disagreement is
/// explained by the two logit margins.
fn report_agreement(label: &str, rows: &[Vec<f32>], r: &Reference) {
    let mut agree = 0;
    for (i, row) in rows.iter().take(r.tokens.len()).enumerate() {
        let (t1, t2, margin) = top2(row);
        if t1 as u32 == r.tokens[i] {
            agree += 1;
            continue;
        }
        let theirs = r.top.get(i).map(|l| {
            let mut l = l.clone();
            l.sort_by(|a, b| b.1.total_cmp(&a.1));
            l.into_iter().take(3).collect::<Vec<_>>()
        });
        eprintln!(
            "  [{label}] pos {i}: ours {t1} (margin {margin:.4} over {t2}); llama.cpp picked {} which we score {:.4} below our pick; llama.cpp top-3 (id, logprob) {theirs:?}",
            r.tokens[i],
            row[t1] - row[r.tokens[i] as usize],
        );
    }
    eprintln!(
        "[{label}] prompt {} tokens: {agree}/{} teacher-forced greedy tokens agree with llama.cpp",
        r.prompt.len(),
        r.tokens.len()
    );
}

#[test]
#[ignore]
fn real_precision_against_the_first_listed() {
    let Some(path) = enabled() else { return };
    let refs = [reference("short"), reference("long")];
    let names = precisions();
    let mut base: Option<Vec<Vec<Vec<f32>>>> = None;
    let cache_dir = PathBuf::from(std::env::var_os("TACHYON_GLIMMER_REF").unwrap());
    let vocab = 202048;
    for name in &names {
        let file = |which: &str| cache_dir.join(format!("logits_{name}_{which}.bin"));
        let cached = ["short", "long"].iter().all(|w| file(w).exists());
        let rows: Vec<Vec<Vec<f32>>> = if cached {
            ["short", "long"]
                .iter()
                .map(|w| {
                    let bytes = std::fs::read(file(w)).unwrap();
                    let all: Vec<f32> = bytes
                        .chunks(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    all.chunks(vocab).map(<[f32]>::to_vec).collect()
                })
                .collect()
        } else {
            let m = load(&path, name);
            let t = std::time::Instant::now();
            let rows: Vec<Vec<Vec<f32>>> = refs.iter().map(|r| tail_logits(&m, r)).collect();
            eprintln!(
                "[{name}] runs {:.1}s, peak {:.2} GB",
                t.elapsed().as_secs_f64(),
                tachyon_mlx::memory().peak as f64 / 1e9
            );
            for (w, r) in ["short", "long"].iter().zip(&rows) {
                let bytes: Vec<u8> = r.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(file(w), bytes).unwrap();
            }
            drop(m);
            tachyon_mlx::memory_clear_cache();
            rows
        };
        for (which, r) in ["short", "long"].iter().zip(&refs) {
            let idx = usize::from(*which == "long");
            report_agreement(&format!("{name} {which}"), &rows[idx], r);
        }
        if let Some(base) = &base {
            for (which, (a, b)) in ["short", "long"].iter().zip(rows.iter().zip(base)) {
                let mut worst = 0f32;
                let mut sum = 0f64;
                let mut flips = 0;
                for (row, (x, y)) in a.iter().zip(b).enumerate() {
                    let d = max_diff(x, y);
                    if d > 0.5 {
                        let at = (0..x.len())
                            .max_by(|&i, &j| (x[i] - y[i]).abs().total_cmp(&(x[j] - y[j]).abs()))
                            .unwrap();
                        let (t1, _, m1) = top2(y);
                        eprintln!(
                            "  {which} row {row}: worst token {at} is {:.3} here and {:.3} in {}; that row's top token {t1} has margin {m1:.3} and logit {:.3}",
                            x[at], y[at], names[0], y[t1]
                        );
                    }
                    worst = worst.max(d);
                    sum += x
                        .iter()
                        .zip(y)
                        .map(|(p, q)| (p - q).abs() as f64)
                        .sum::<f64>()
                        / x.len() as f64;
                    let (tx, _, _) = top2(x);
                    let (ty, _, my) = top2(y);
                    if tx != ty {
                        flips += 1;
                        eprintln!("  flip vs {}: its margin {my:.3}", names[0]);
                    }
                }
                eprintln!(
                    "[{name} vs {}] {which}: max |dlogit| {worst:.4}, mean |dlogit| {:.5}, top-1 flips {flips}/{}",
                    names[0],
                    sum / a.len() as f64,
                    a.len()
                );
            }
        } else {
            base = Some(rows);
        }
    }
}

#[test]
#[ignore]
fn real_teacher_forced_against_llama_cpp() {
    let Some(path) = enabled() else { return };
    let name = precisions().remove(0);
    let m = load(&path, &name);
    for which in ["short", "long"] {
        let r = reference(which);
        report_agreement(&format!("{name} {which}"), &tail_logits(&m, &r), &r);
    }
}

/// How large the activations get, to judge whether f16 can hold them.
#[test]
#[ignore]
fn real_activation_ranges() {
    let Some(path) = enabled() else { return };
    let m = load(&path, "f32a16");
    m.measure_ranges(true);
    for which in ["short", "long"] {
        let r = reference(which);
        let ids: Vec<u32> = r.prompt.iter().copied().take(600).collect();
        let mut cache = m.new_cache();
        m.extend(&ids, &mut cache).unwrap();
        let rows = m.take_ranges();
        let mut peak = [0f32; 5];
        let mut at = [0usize; 5];
        for (i, row) in rows.iter().enumerate() {
            for k in 0..5 {
                if row[k] > peak[k] {
                    peak[k] = row[k];
                    at[k] = i % m.cfg.layers;
                }
            }
        }
        eprintln!(
            "[{which}] {} tokens, largest |value| and its layer: attention out {:.0} (layer {}), residual after attention {:.0} ({}), mlp act {:.0} ({}), mlp out {:.0} ({}), residual after layer {:.0} ({}); f16 holds 65504",
            ids.len(),
            peak[0],
            at[0],
            peak[1],
            at[1],
            peak[2],
            at[2],
            peak[3],
            at[3],
            peak[4],
            at[4]
        );
    }
}

/// A one-row forward against the matching row of a 16-row forward (what a
/// speculative verify does): how far the logits move, and whether the greedy
/// pick ever changes.
#[test]
#[ignore]
fn real_one_row_against_a_sixteen_row_forward() {
    let Some(path) = enabled() else { return };
    let name = precisions().remove(0);
    let m = load(&path, &name);
    let vocab = m.cfg.vocab;
    for which in ["short", "long"] {
        let r = reference(which);
        let mut ids = r.prompt.clone();
        ids.extend(&r.tokens);
        let head = ids.len() - 64;
        let mut worst = 0f32;
        let mut flips = 0;
        let mut rows = 0;
        let mut batched = m.new_cache();
        let mut single = m.new_cache();
        m.extend(&ids[..head], &mut batched).unwrap();
        m.extend(&ids[..head], &mut single).unwrap();
        for block in ids[head..].chunks(16) {
            let (h, _) = m.forward(block, &mut batched, &[]).unwrap();
            let many = host(&m.head(&h).unwrap());
            for (i, &t) in block.iter().enumerate() {
                let one = host(&m.forward_last(&[t], &mut single).unwrap());
                let row = &many[i * vocab..(i + 1) * vocab];
                worst = worst.max(max_diff(&one, row));
                let (a, _, margin) = top2(&one);
                let (b, _, _) = top2(row);
                rows += 1;
                if a != b {
                    flips += 1;
                    eprintln!("  [{which}] row {i}: picks differ, one-row margin {margin:.4}");
                }
            }
        }
        eprintln!(
            "[{name} {which}] 16-row blocks vs one-row steps over {rows} rows: max |dlogit| {worst:.5}, greedy picks differ in {flips}"
        );
    }
}
