//! A tiny random-weight model against a plain f32 implementation written here
//! (no MLX, no cache, whole sequence at once).

use std::collections::HashMap;

use tachyon_core::DType;
use tachyon_mlx::MlxArray;

use super::*;

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub(crate) fn tiny_config(window: usize) -> GlimmerConfig {
    let layers = 4;
    GlimmerConfig {
        vocab: 96,
        hidden: 128,
        intermediate: 256,
        layers,
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        rope_theta: 10000.0,
        sliding_window: window,
        full_attention: (0..layers).map(|i| i % 4 == 3).collect(),
        logit_scale: 0.25,
        logit_softcap: 20.0,
        max_positions: 4096,
        bos: 1,
        eos: vec![2],
    }
}

pub(crate) struct Tiny {
    pub cfg: GlimmerConfig,
    matrices: HashMap<String, Q4Affine>,
    vectors: HashMap<String, Vec<f32>>,
}

fn random_matrix(rng: &mut Rng, rows: usize, cols: usize, gain: f32) -> Q4Affine {
    let groups = rows * cols / Q4Affine::GROUP;
    let codes = (0..rows * cols / 8).map(|_| rng.next() as u32).collect();
    let scales: Vec<f32> = (0..groups)
        .map(|_| gain * (0.5 + rng.unit()) / 16.0)
        .collect();
    let biases = scales
        .iter()
        .map(|s| -7.5 * s + 0.01 * (rng.unit() - 0.5))
        .collect();
    Q4Affine {
        rows,
        cols,
        codes,
        scales,
        biases,
    }
}

impl Tiny {
    pub(crate) fn new(seed: u64, window: usize) -> Self {
        let cfg = tiny_config(window);
        let mut rng = Rng::new(seed);
        let (d, f, hd) = (cfg.hidden, cfg.intermediate, cfg.head_dim);
        let mut m = HashMap::new();
        let mut v = HashMap::new();
        m.insert(
            "token_embd.weight".into(),
            random_matrix(&mut rng, cfg.vocab, d, 1.0),
        );
        m.insert(
            "output.weight".into(),
            random_matrix(&mut rng, cfg.vocab, d, 1.0),
        );
        let vec_of =
            |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 0.5 + rng.unit()).collect() };
        v.insert("output_norm.weight".into(), vec_of(&mut rng, d));
        for i in 0..cfg.layers {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            for (n, r, c) in [
                ("attn_q", cfg.heads * hd, d),
                ("attn_k", cfg.kv_heads * hd, d),
                ("attn_v", cfg.kv_heads * hd, d),
                ("attn_gate", cfg.heads * hd, d),
                ("attn_output", d, cfg.heads * hd),
                ("ffn_gate", f, d),
                ("ffn_up", f, d),
                ("ffn_down", d, f),
            ] {
                m.insert(p(n), random_matrix(&mut rng, r, c, 1.0));
            }
            for n in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
            ] {
                v.insert(p(n), vec_of(&mut rng, d));
            }
            v.insert(p("attn_q_norm"), vec![3.87; hd]);
            v.insert(
                p("attn_k_norm"),
                if i % 2 == 0 {
                    vec![1.0; hd]
                } else {
                    vec_of(&mut rng, hd)
                },
            );
        }
        Self {
            cfg,
            matrices: m,
            vectors: v,
        }
    }
}

impl WeightSource for Tiny {
    fn config(&self) -> &GlimmerConfig {
        &self.cfg
    }
    fn matrix(&self, name: &str) -> R<Q4Affine> {
        Ok(self.matrices[name].clone())
    }
    fn vector(&self, name: &str) -> R<Vec<f32>> {
        Ok(self.vectors[name].clone())
    }
}

pub(crate) fn model(t: &Tiny, prec: Precision) -> Model {
    Model::from_source(t, prec).unwrap()
}

// ---- the plain implementation ----------------------------------------------

struct Dense {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
}

impl Dense {
    fn of(m: &Q4Affine) -> Self {
        let mut w = vec![0.0; m.rows * m.cols];
        for r in 0..m.rows {
            for c in 0..m.cols {
                let word = m.codes[r * m.cols / 8 + c / 8];
                let q = ((word >> (4 * (c % 8))) & 15) as f32;
                let g = (r * m.cols + c) / Q4Affine::GROUP;
                w[r * m.cols + c] = m.scales[g] * q + m.biases[g];
            }
        }
        Self {
            rows: m.rows,
            cols: m.cols,
            w,
        }
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        (0..self.rows)
            .map(|r| {
                self.w[r * self.cols..(r + 1) * self.cols]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }
}

fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * s * w.map_or(1.0, |w| w[i]))
        .collect()
}

fn rope(x: &mut [f32], pos: usize, theta: f32) {
    let d = x.len();
    for i in 0..d / 2 {
        let a = pos as f32 * theta.powf(-(2.0 * i as f32) / d as f32);
        let (s, c) = a.sin_cos();
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) struct Plain {
    cfg: GlimmerConfig,
    mats: HashMap<String, Dense>,
    vecs: HashMap<String, Vec<f32>>,
}

impl Plain {
    pub(crate) fn new(t: &Tiny) -> Self {
        Self {
            cfg: t.cfg.clone(),
            mats: t
                .matrices
                .iter()
                .map(|(k, m)| (k.clone(), Dense::of(m)))
                .collect(),
            vecs: t.vectors.clone(),
        }
    }

    /// Logits of every position, and the residual entering each layer (plus
    /// the output of the last) for every position.
    pub(crate) fn run(&self, toks: &[u32]) -> (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>) {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let n = toks.len();
        let emb = &self.mats["token_embd.weight"];
        let mut x: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                let row = &emb.w[t as usize * emb.cols..(t as usize + 1) * emb.cols];
                rms(row, None, c.rms_eps)
            })
            .collect();
        let mut inputs = Vec::new();
        for i in 0..c.layers {
            inputs.push(x.clone());
            let m = |s: &str| &self.mats[&format!("blk.{i}.{s}.weight")];
            let v = |s: &str| &self.vecs[&format!("blk.{i}.{s}.weight")];
            let mut qs = Vec::new();
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            let mut gates = Vec::new();
            for (p, xp) in x.iter().enumerate() {
                let h = rms(xp, Some(v("attn_norm")), c.rms_eps);
                let mut q = m("attn_q").apply(&h);
                let mut k = m("attn_k").apply(&h);
                for head in 0..nh {
                    let s = &mut q[head * hd..(head + 1) * hd];
                    s.copy_from_slice(&rms(s, Some(v("attn_q_norm")), c.rms_eps));
                    if !c.full_attention[i] {
                        rope(s, p, c.rope_theta);
                    }
                }
                for head in 0..nkv {
                    let s = &mut k[head * hd..(head + 1) * hd];
                    s.copy_from_slice(&rms(s, Some(v("attn_k_norm")), c.rms_eps));
                    if !c.full_attention[i] {
                        rope(s, p, c.rope_theta);
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(m("attn_v").apply(&h));
                gates.push(m("attn_gate").apply(&h));
            }
            let mut next = Vec::new();
            for p in 0..n {
                let mut out = vec![0.0; nh * hd];
                for head in 0..nh {
                    let kv = head / (nh / nkv);
                    let lo = if c.full_attention[i] {
                        0
                    } else {
                        (p + 1).saturating_sub(c.sliding_window)
                    };
                    let q = &qs[p][head * hd..(head + 1) * hd];
                    let scores: Vec<f32> = (lo..=p)
                        .map(|j| {
                            let k = &ks[j][kv * hd..(kv + 1) * hd];
                            q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                        })
                        .collect();
                    let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                    let z: f32 = e.iter().sum();
                    for (idx, j) in (lo..=p).enumerate() {
                        for d in 0..hd {
                            out[head * hd + d] += e[idx] / z * vs[j][kv * hd + d];
                        }
                    }
                }
                for (o, g) in out.iter_mut().zip(&gates[p]) {
                    *o *= sigmoid(*g);
                }
                let a = m("attn_output").apply(&out);
                let a = rms(&a, Some(v("post_attention_norm")), c.post_norm_eps);
                let y: Vec<f32> = x[p].iter().zip(&a).map(|(a, b)| a + b).collect();
                let h = rms(&y, Some(v("ffn_norm")), c.rms_eps);
                let g = m("ffn_gate").apply(&h);
                let u = m("ffn_up").apply(&h);
                let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g * sigmoid(*g) * u).collect();
                let f = m("ffn_down").apply(&act);
                let f = rms(&f, Some(v("post_ffw_norm")), c.post_norm_eps);
                next.push(y.iter().zip(&f).map(|(a, b)| a + b).collect());
            }
            x = next;
        }
        inputs.push(x.clone());
        let head = &self.mats["output.weight"];
        let logits = x
            .iter()
            .map(|xp| {
                let h = rms(xp, Some(&self.vecs["output_norm.weight"]), c.rms_eps);
                head.apply(&h)
                    .iter()
                    .map(|l| {
                        let l = l * c.logit_scale;
                        c.logit_softcap * (l / c.logit_softcap).tanh()
                    })
                    .collect()
            })
            .collect();
        (logits, inputs)
    }
}

// ---- helpers -----------------------------------------------------------------

fn tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.next() % vocab as u64) as u32).collect()
}

pub(super) fn host(a: &MlxArray) -> Vec<f32> {
    a.astype(DType::F32).unwrap().to_vec_f32().unwrap()
}

pub(super) fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn all_logits(m: &Model, cache: &mut Cache, ids: &[u32]) -> Vec<f32> {
    let (h, _) = m.forward(ids, cache, &[]).unwrap();
    host(&m.head(&h).unwrap())
}

fn argmax_rows(l: &[f32], vocab: usize) -> Vec<usize> {
    l.chunks(vocab)
        .map(|r| {
            r.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        })
        .collect()
}

const F32: Precision = Precision::uniform(DType::F32);

// ---- tests -------------------------------------------------------------------

#[test]
fn matches_the_plain_implementation() {
    let t = Tiny::new(1, 8);
    let m = model(&t, F32);
    let toks = tokens(7, 37, t.cfg.vocab);
    let got = all_logits(&m, &mut m.new_cache(), &toks);
    let want: Vec<f32> = Plain::new(&t).run(&toks).0.concat();
    let d = max_diff(&got, &want);
    assert!(d < 2e-3, "max |dlogit| {d}");
    assert_eq!(
        argmax_rows(&got, t.cfg.vocab),
        argmax_rows(&want, t.cfg.vocab)
    );
}

#[test]
fn chunked_prefill_matches_single_pass() {
    let t = Tiny::new(2, 8);
    let m = model(&t, F32);
    let toks = tokens(8, 61, t.cfg.vocab);
    let whole = all_logits(&m, &mut m.new_cache(), &toks);
    for size in [1usize, 5, 8, 9, 16, 23] {
        let mut cache = m.new_cache();
        let mut got = Vec::new();
        for c in toks.chunks(size) {
            got.extend(all_logits(&m, &mut cache, c));
        }
        assert_eq!(cache.len(), toks.len());
        let d = max_diff(&got, &whole);
        assert!(d < 1e-3, "chunk {size}: max |dlogit| {d}");
        assert_eq!(
            argmax_rows(&got, t.cfg.vocab),
            argmax_rows(&whole, t.cfg.vocab)
        );
    }
}

#[test]
fn step_by_step_matches_batch_in_every_precision() {
    let t = Tiny::new(3, 8);
    let toks = tokens(9, 30, t.cfg.vocab);
    for prec in [F32, Precision::uniform(DType::BF16)] {
        let m = model(&t, prec);
        let batch = all_logits(&m, &mut m.new_cache(), &toks);
        let mut cache = m.new_cache();
        let mut steps = Vec::new();
        for &tok in &toks {
            steps.extend(host(&m.forward_last(&[tok], &mut cache).unwrap()));
        }
        let d = max_diff(&steps, &batch);
        let tol = if prec == F32 { 1e-3 } else { 0.5 };
        assert!(d < tol, "{prec:?}: max |dlogit| {d}");
        eprintln!("{:?}: step vs batch max |dlogit| {d}", prec.activations);
    }
}

#[test]
fn truncate_and_replay_past_the_window_and_the_ring() {
    let t = Tiny::new(4, 8);
    let m = model(&t, F32);
    let vocab = t.cfg.vocab;
    // Long enough that the ring (window + slack) has wrapped.
    let base = tokens(10, 1300, vocab);
    let mut cache = m.new_cache();
    m.extend(&base, &mut cache).unwrap();
    assert_eq!(cache.len(), 1300);
    for back in [1usize, 7, 16, 100, 1000, 1025] {
        let keep = 1300 - back;
        assert!(cache.can_truncate(keep), "back {back}");
        let mut c = m.new_cache();
        m.extend(&base, &mut c).unwrap();
        // A verify of 16 rows, then roll back and continue differently.
        let verify = tokens(11 + back as u64, 16, vocab);
        m.extend(&verify, &mut c).unwrap();
        assert!(c.can_truncate(keep), "back {back}");
        c.truncate(keep).unwrap();
        assert_eq!(c.len(), keep);
        let tail = tokens(20 + back as u64, 12, vocab);
        let got = all_logits(&m, &mut c, &tail);
        let mut fresh = m.new_cache();
        let mut seq = base[..keep].to_vec();
        m.extend(&seq, &mut fresh).unwrap();
        seq.extend(&tail);
        let want = all_logits(&m, &mut fresh, &tail);
        let d = max_diff(&got, &want);
        assert!(d < 1e-3, "back {back}: max |dlogit| {d}");
    }
    assert!(cache.can_truncate(1300 - 1041));
    assert!(!cache.can_truncate(1300 - 1042));
    assert!(cache.truncate(1300 - 1042).is_err());
    assert!(cache.can_truncate(0));
}

#[test]
fn a_second_truncation_remembers_what_the_ring_overwrote() {
    let t = Tiny::new(4, 8);
    let m = model(&t, F32);
    let vocab = t.cfg.vocab;
    let mut cache = m.new_cache();
    m.extend(&tokens(10, 1300, vocab), &mut cache).unwrap();
    // The ring (1048 slots) now holds positions 252..1300.
    cache.truncate(300).unwrap();
    assert!(cache.can_truncate(259));
    assert!(!cache.can_truncate(258));
    m.extend(&tokens(11, 20, vocab), &mut cache).unwrap();
    assert!(!cache.can_truncate(100));
    assert!(cache.truncate(100).is_err());

    cache.truncate(0).unwrap();
    let toks = tokens(12, 40, vocab);
    let got = all_logits(&m, &mut cache, &toks);
    let want = all_logits(&m, &mut m.new_cache(), &toks);
    assert!(max_diff(&got, &want) < 1e-3);
    assert!(cache.can_truncate(10));
}

#[test]
fn a_long_run_matches_the_plain_implementation_after_the_ring_wraps() {
    let t = Tiny::new(5, 8);
    let m = model(&t, F32);
    let toks = tokens(12, 1150, t.cfg.vocab);
    let mut cache = m.new_cache();
    let mut got = Vec::new();
    for c in toks[..1100].chunks(300) {
        got.extend(all_logits(&m, &mut cache, c));
    }
    for &tok in &toks[1100..] {
        got.extend(all_logits(&m, &mut cache, &[tok]));
    }
    let want: Vec<f32> = Plain::new(&t).run(&toks).0.concat();
    let d = max_diff(&got[1090 * t.cfg.vocab..], &want[1090 * t.cfg.vocab..]);
    assert!(d < 3e-3, "max |dlogit| {d}");
}

#[test]
fn one_pass_larger_than_the_ring_slack_is_split() {
    let t = Tiny::new(6, 8);
    let m = model(&t, F32);
    let toks = tokens(13, 2300, t.cfg.vocab);
    let mut a = m.new_cache();
    let (h, _) = m.forward(&toks, &mut a, &[]).unwrap();
    assert_eq!(h.shape(), vec![1, 2300, t.cfg.hidden]);
    let mut b = m.new_cache();
    for c in toks.chunks(500) {
        m.extend(c, &mut b).unwrap();
    }
    let la = host(&m.forward_last(&[5], &mut a).unwrap());
    let lb = host(&m.forward_last(&[5], &mut b).unwrap());
    assert!(max_diff(&la, &lb) < 1e-3);
}

#[test]
fn capture_rows_are_the_layer_inputs() {
    let t = Tiny::new(7, 8);
    let m = model(&t, F32);
    let toks = tokens(14, 25, t.cfg.vocab);
    let (_, inputs) = Plain::new(&t).run(&toks);
    let capture = [1usize, 3, 4];
    let mut cache = m.new_cache();
    let (h, cap) = m.forward(&toks, &mut cache, &capture).unwrap();
    let cap = cap.unwrap();
    let d = t.cfg.hidden;
    assert_eq!(cap.shape(), vec![1, 25, 3 * d]);
    let cap = host(&cap);
    for (slot, &layer) in capture.iter().enumerate() {
        for p in 0..25 {
            let got = &cap[p * 3 * d + slot * d..p * 3 * d + (slot + 1) * d];
            let want = &inputs[layer][p];
            assert!(max_diff(got, want) < 1e-2, "layer {layer} row {p}");
        }
    }
    assert_eq!(h.shape(), vec![1, 25, d]);
    // Capture across chunks equals one pass.
    let mut c2 = m.new_cache();
    let mut parts = Vec::new();
    for c in toks.chunks(10) {
        parts.extend(host(&m.forward(c, &mut c2, &capture).unwrap().1.unwrap()));
    }
    assert!(max_diff(&parts, &cap) < 1e-3);
    assert!(m.forward(&toks, &mut m.new_cache(), &[5]).is_err());
}

#[test]
fn embed_returns_raw_table_rows() {
    let t = Tiny::new(8, 8);
    let m = model(&t, F32);
    let e = host(&m.embed(&[3, 9]).unwrap());
    let plain = Plain::new(&t);
    let emb = &plain.mats["token_embd.weight"];
    for (i, tok) in [3usize, 9].iter().enumerate() {
        let want = &emb.w[tok * emb.cols..(tok + 1) * emb.cols];
        assert!(max_diff(&e[i * emb.cols..(i + 1) * emb.cols], want) < 1e-5);
    }
}

#[test]
fn token_ids_outside_the_vocabulary_are_refused() {
    let t = Tiny::new(10, 8);
    let m = model(&t, F32);
    let vocab = t.cfg.vocab as u32;
    assert!(m.embed(&[0, vocab - 1]).is_ok());
    assert!(m.embed(&[1, vocab]).is_err());
    assert!(m.embed(&[u32::MAX]).is_err());
    let mut cache = m.new_cache();
    assert!(m.forward(&[3, vocab + 5], &mut cache, &[]).is_err());
    assert!(m.forward_last(&[vocab], &mut cache).is_err());
    assert_eq!(cache.len(), 0);
}

#[test]
fn head_applies_scale_and_softcap_to_head_raw() {
    let t = Tiny::new(11, 8);
    let m = model(&t, F32);
    let (h, _) = m
        .forward(&tokens(16, 6, t.cfg.vocab), &mut m.new_cache(), &[])
        .unwrap();
    let raw = host(&m.head_raw(&h).unwrap());
    let full = host(&m.head(&h).unwrap());
    let cap = t.cfg.logit_softcap;
    let want: Vec<f32> = raw
        .iter()
        .map(|r| cap * (r * t.cfg.logit_scale / cap).tanh())
        .collect();
    assert!(max_diff(&full, &want) < 1e-4);
    assert!(raw.iter().any(|r| (r * t.cfg.logit_scale).abs() > 0.5));
}

#[test]
fn bf16_and_f16_stay_near_f32() {
    let t = Tiny::new(9, 8);
    let toks = tokens(15, 40, t.cfg.vocab);
    let want = all_logits(&model(&t, F32), &mut model(&t, F32).new_cache(), &toks);
    for prec in [
        Precision::uniform(DType::BF16),
        Precision::uniform(DType::F16),
        Precision {
            activations: DType::BF16,
            residual: DType::F32,
            affine: DType::BF16,
            kv: DType::BF16,
        },
    ] {
        let m = model(&t, prec);
        let got = all_logits(&m, &mut m.new_cache(), &toks);
        let d = max_diff(&got, &want);
        eprintln!("{prec:?}: max |dlogit| vs f32 {d}");
        assert!(d < 1.0, "{prec:?}: {d}");
    }
}
