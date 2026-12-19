//! The forward against a plain f32 implementation written here from the
//! model description, on a tiny random-weight model with a window of 8.

use std::collections::HashMap;

use tachyon_engine::worker::DecodeGraph;

use super::*;
use crate::device::Host;
use crate::kernels::{self, Cpu};
use crate::{PortableGraph, Runner};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

const WINDOW: usize = 8;

fn config() -> GlimmerConfig {
    GlimmerConfig {
        vocab: 32,
        hidden: 64,
        intermediate: 96,
        layers: 8,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        rope_theta: 10000.0,
        sliding_window: WINDOW,
        full_attention: (0..8).map(|i| i % 4 == 3).collect(),
        logit_scale: 0.3,
        logit_softcap: 20.0,
        max_positions: 4096,
        bos: 1,
        eos: vec![2],
    }
}

fn random_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Q4Affine {
    let groups = rows * cols / Q4Affine::GROUP;
    let scales: Vec<f32> = (0..groups).map(|_| rng.range(0.01, 0.04)).collect();
    let biases = scales
        .iter()
        .map(|s| -8.0 * s + rng.range(-0.01, 0.01))
        .collect();
    Q4Affine {
        rows,
        cols,
        codes: (0..rows * cols / 8).map(|_| rng.next() as u32).collect(),
        scales,
        biases,
    }
}

fn dequantize(m: &Q4Affine) -> Vec<f32> {
    (0..m.rows * m.cols)
        .map(|i| {
            let q = (m.codes[i / 8] >> (4 * (i % 8))) & 15;
            let g = i / Q4Affine::GROUP;
            m.scales[g] * q as f32 + m.biases[g]
        })
        .collect()
}

struct Fixture {
    cfg: GlimmerConfig,
    mats: HashMap<String, Q4Affine>,
    vecs: HashMap<String, Vec<f32>>,
}

impl Source for Fixture {
    fn config(&self) -> &GlimmerConfig {
        &self.cfg
    }

    fn matrix(&self, name: &str) -> Result<Q4Affine, Error> {
        self.mats
            .get(name)
            .cloned()
            .ok_or_else(|| Error::InvalidConfig(format!("no {name}")))
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.vecs
            .get(name)
            .cloned()
            .ok_or_else(|| Error::InvalidConfig(format!("no {name}")))
    }
}

fn fixture(seed: u64) -> Fixture {
    let c = config();
    let mut rng = Rng(seed);
    let (d, ff, hd) = (c.hidden, c.intermediate, c.head_dim);
    let (qd, kd) = (c.heads * hd, c.kv_heads * hd);
    let mut f = Fixture {
        cfg: c.clone(),
        mats: HashMap::new(),
        vecs: HashMap::new(),
    };
    let mut mat = |f: &mut Fixture, n: String, r, k| {
        f.mats.insert(n, random_matrix(&mut rng, r, k));
    };
    mat(&mut f, "token_embd.weight".into(), c.vocab, d);
    mat(&mut f, "output.weight".into(), c.vocab, d);
    for i in 0..c.layers {
        let n = |s: &str| format!("blk.{i}.{s}.weight");
        for (s, r, k) in [
            ("attn_q", qd, d),
            ("attn_k", kd, d),
            ("attn_v", kd, d),
            ("attn_gate", qd, d),
            ("attn_output", d, qd),
            ("ffn_gate", ff, d),
            ("ffn_up", ff, d),
            ("ffn_down", d, ff),
        ] {
            mat(&mut f, n(s), r, k);
        }
    }
    let mut vec = |f: &mut Fixture, n: String, len: usize| {
        let v = (0..len).map(|_| rng.range(0.5, 1.8)).collect();
        f.vecs.insert(n, v);
    };
    vec(&mut f, "output_norm.weight".into(), d);
    for i in 0..c.layers {
        let n = |s: &str| format!("blk.{i}.{s}.weight");
        for (s, len) in [
            ("attn_norm", d),
            ("post_attention_norm", d),
            ("ffn_norm", d),
            ("post_ffw_norm", d),
            ("attn_q_norm", hd),
            ("attn_k_norm", hd),
        ] {
            vec(&mut f, n(s), len);
        }
    }
    f
}

/// The model in plain f32, one token at a time, rotating adjacent lane pairs
/// as the GGUF layout requires. Returns the logits of every position.
fn plain_logits(f: &Fixture, ids: &[u32]) -> Vec<Vec<f32>> {
    let c = &f.cfg;
    let (d, hd, kvh) = (c.hidden, c.head_dim, c.kv_heads);
    let w = |n: &str| dequantize(&f.mats[n]);
    let norm = |x: &[f32], wt: Option<&[f32]>, eps: f32| -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| v * s * wt.map_or(1.0, |w| w[i]))
            .collect()
    };
    let mv = |m: &[f32], x: &[f32]| -> Vec<f32> {
        m.chunks(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let embed = w("token_embd.weight");
    let head = w("output.weight");
    let layers: Vec<HashMap<&str, Vec<f32>>> = (0..c.layers)
        .map(|i| {
            [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_gate",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ]
            .into_iter()
            .map(|s| (s, w(&format!("blk.{i}.{s}.weight"))))
            .collect()
        })
        .collect();
    let mut keys = vec![Vec::<Vec<f32>>::new(); c.layers];
    let mut vals = vec![Vec::<Vec<f32>>::new(); c.layers];
    let mut out = Vec::new();
    for (pos, &t) in ids.iter().enumerate() {
        let mut h = norm(
            &embed[t as usize * d..(t as usize + 1) * d],
            None,
            c.rms_eps,
        );
        for i in 0..c.layers {
            let m = &layers[i];
            let vecs = |s: &str| &f.vecs[&format!("blk.{i}.{s}.weight")][..];
            let full = c.full_attention[i];
            let x = norm(&h, Some(vecs("attn_norm")), c.rms_eps);
            let mut q = mv(&m["attn_q"], &x);
            let mut k = mv(&m["attn_k"], &x);
            let v = mv(&m["attn_v"], &x);
            for (buf, wt) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for head in buf.chunks_mut(hd) {
                    let n = norm(head, Some(vecs(wt)), c.rms_eps);
                    head.copy_from_slice(&n);
                }
                if !full {
                    for head in buf.chunks_mut(hd) {
                        for p in 0..hd / 2 {
                            let a = pos as f32 * c.rope_theta.powf(-2.0 * p as f32 / hd as f32);
                            let (s, co) = a.sin_cos();
                            let (x0, x1) = (head[2 * p], head[2 * p + 1]);
                            head[2 * p] = x0 * co - x1 * s;
                            head[2 * p + 1] = x0 * s + x1 * co;
                        }
                    }
                }
            }
            keys[i].push(k);
            vals[i].push(v);
            let mut att = vec![0f32; c.heads * hd];
            let first = if full {
                0
            } else {
                (pos + 1).saturating_sub(c.sliding_window)
            };
            for hh in 0..c.heads {
                let kv = hh / (c.heads / kvh);
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut sc: Vec<f32> = (first..=pos)
                    .map(|p| {
                        let kk = &keys[i][p][kv * hd..(kv + 1) * hd];
                        qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                sc.iter_mut().for_each(|s| *s = (*s - mx).exp());
                let z: f32 = sc.iter().sum();
                for (j, p) in (first..=pos).enumerate() {
                    for e in 0..hd {
                        att[hh * hd + e] += sc[j] / z * vals[i][p][kv * hd + e];
                    }
                }
            }
            let g = mv(&m["attn_gate"], &x);
            for (a, g) in att.iter_mut().zip(&g) {
                *a *= sigmoid(*g);
            }
            let o = norm(
                &mv(&m["attn_output"], &att),
                Some(vecs("post_attention_norm")),
                c.post_norm_eps,
            );
            h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let x = norm(&h, Some(vecs("ffn_norm")), c.rms_eps);
            let (g, u) = (mv(&m["ffn_gate"], &x), mv(&m["ffn_up"], &x));
            let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            let y = norm(
                &mv(&m["ffn_down"], &act),
                Some(vecs("post_ffw_norm")),
                c.post_norm_eps,
            );
            h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        let x = norm(&h, Some(&f.vecs["output_norm.weight"]), c.rms_eps);
        out.push(
            mv(&head, &x)
                .iter()
                .map(|l| 20.0 * (l * c.logit_scale / 20.0).tanh())
                .collect(),
        );
    }
    out
}

fn host(name: &str) -> Host {
    Host::new(kernels::create(name).unwrap())
}

fn load(f: &Fixture, dev: &mut Host, slack: usize) -> MuseGlimmer<Host> {
    let mut net = MuseGlimmer::load(f, dev).unwrap();
    net.trim_slack = slack;
    net
}

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| (rng.next() % 32) as u32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn feed(
    net: &MuseGlimmer<Host>,
    dev: &Host,
    st: &mut State<Vec<f32>>,
    ids: &[u32],
    chunk: usize,
) -> Vec<f32> {
    let parts: Vec<&[u32]> = ids.chunks(chunk).collect();
    let mut last = None;
    for (i, p) in parts.iter().enumerate() {
        last = net.forward(dev, st, p, i + 1 == parts.len()).unwrap();
    }
    last.unwrap()
}

#[test]
fn matches_plain_f32_beyond_the_window() {
    let f = fixture(7);
    let ids = tokens(45, 3);
    let truth = plain_logits(&f, &ids);
    let mut dev = host("cpu");
    let net = load(&f, &mut dev, 2);
    let mut st = net.new_state(&dev).unwrap();
    for (i, &t) in ids.iter().enumerate() {
        let got = net.forward(&dev, &mut st, &[t], true).unwrap().unwrap();
        let d = max_diff(&got, &truth[i]);
        assert!(d < 1e-3, "position {i}: {d}");
    }
    let (kv, kd) = (f.cfg.kv_heads * f.cfg.head_dim, 4);
    let sliding = 6 * 2 * (WINDOW - 1 + 2) * kv * kd;
    let full = 2 * 2 * ids.len() * kv * kd;
    assert!(
        st.bytes(|b| dev.len(b)) <= sliding + full,
        "sliding layers keep more than the window plus the slack"
    );
}

#[test]
fn chunked_prefill_matches_single_prefill() {
    let f = fixture(11);
    let ids = tokens(37, 5);
    let truth = plain_logits(&f, &ids).pop().unwrap();
    let mut dev = host("cpu");
    let net = load(&f, &mut dev, 3);
    let mut results = Vec::new();
    for chunk in [37, 16, 12, 7, 1] {
        let mut st = net.new_state(&dev).unwrap();
        let got = feed(&net, &dev, &mut st, &ids, chunk);
        assert!(max_diff(&got, &truth) < 1e-3, "chunk {chunk}");
        assert_eq!(st.len, ids.len());
        results.push(got);
    }
    for r in &results[1..] {
        assert!(max_diff(r, &results[0]) < 1e-4);
    }
}

#[test]
fn slack_does_not_change_the_result() {
    let f = fixture(13);
    let ids = tokens(60, 9);
    let mut dev = host("cpu");
    let mut outs = Vec::new();
    for slack in [0, 5, 10_000] {
        let net = load(&f, &mut dev, slack);
        let mut st = net.new_state(&dev).unwrap();
        outs.push(feed(&net, &dev, &mut st, &ids, 11));
    }
    assert_eq!(outs[0], outs[2]);
    assert_eq!(outs[1], outs[2]);
}

#[test]
fn reset_and_resume_through_the_graph() {
    let f = fixture(17);
    let ids = tokens(30, 2);
    let truth = plain_logits(&f, &ids);
    let mut dev = host("cpu");
    let model = load(&f, &mut dev, 4);
    let run = Box::new(Runner {
        dev,
        model,
        state: None,
    });
    let mut g = PortableGraph::of_run(run, 0);
    g.set_prefill_chunk(10);
    let first = g.prefill(&ids[..20]).unwrap();
    assert!(max_diff(&first, &truth[19]) < 1e-3);
    let next = g.decode(ids[20]).unwrap();
    assert!(max_diff(&next, &truth[20]) < 1e-3);
    let resumed = g.prefill(&ids).unwrap();
    assert_eq!(g.reused_tokens(), 21);
    assert!(max_diff(&resumed, &truth[29]) < 1e-3);
    g.reset();
    assert_eq!(g.state_bytes(), 0);
    let again = g.prefill(&ids[..20]).unwrap();
    assert_eq!(again, first);
    assert_eq!(g.reused_tokens(), 0);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_model_stays_close_to_plain_f32() {
    if !crate::neon::supported() {
        return;
    }
    let f = fixture(19);
    let ids = tokens(40, 4);
    let truth = plain_logits(&f, &ids).pop().unwrap();
    let mut dev = host("neon-i8");
    let net = load(&f, &mut dev, 2);
    let mut st = net.new_state(&dev).unwrap();
    let got = feed(&net, &dev, &mut st, &ids, 9);
    assert!(max_diff(&got, &truth) < 5e-3, "{}", max_diff(&got, &truth));
}

#[test]
fn reference_kernel_reads_group_32_with_f32_scales() {
    let mut rng = Rng(23);
    let m = random_matrix(&mut rng, 24, 96);
    let w = dequantize(&m);
    let l = linear_of(m, 0).unwrap();
    let x: Vec<f32> = (0..3 * 96).map(|_| rng.range(-1.0, 1.0)).collect();
    let _ = Cpu;
    for rows in [1, 3] {
        let mut y = vec![0f32; rows * 24];
        crate::reference::linear(&l, &x[..rows * 96], rows, &mut y);
        for r in 0..rows {
            for n in 0..24 {
                let t: f32 = (0..96).map(|j| w[n * 96 + j] * x[r * 96 + j]).sum();
                assert!((y[r * 24 + n] - t).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn permuted_heads_rotate_like_adjacent_pairs() {
    let mut rng = Rng(29);
    let mut m = random_matrix(&mut rng, 32, 32);
    let before = dequantize(&m);
    permute_heads(&mut m, 16);
    let after = dequantize(&m);
    for r in 0..32 {
        let src = r / 16 * 16 + deinterleave(r % 16, 16);
        assert_eq!(
            after[r * 32..(r + 1) * 32],
            before[src * 32..(src + 1) * 32]
        );
    }
    let v: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let p = permute_vector(&v, 16);
    assert_eq!(&p[..4], &[0.0, 2.0, 4.0, 6.0]);
    assert_eq!(&p[8..12], &[1.0, 3.0, 5.0, 7.0]);
}

fn fixture_of(file: &GlimmerFile) -> Fixture {
    let cfg = file.config().clone();
    let mut f = Fixture {
        cfg: cfg.clone(),
        mats: HashMap::new(),
        vecs: HashMap::new(),
    };
    for n in ["token_embd", "output"] {
        let n = format!("{n}.weight");
        f.mats.insert(n.clone(), file.matrix(&n).unwrap());
    }
    f.vecs.insert(
        "output_norm.weight".into(),
        file.vector("output_norm.weight").unwrap(),
    );
    for i in 0..cfg.layers {
        for s in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_gate",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            let n = format!("blk.{i}.{s}.weight");
            f.mats.insert(n.clone(), file.matrix(&n).unwrap());
        }
        for s in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
            "attn_q_norm",
            "attn_k_norm",
        ] {
            let n = format!("blk.{i}.{s}.weight");
            f.vecs.insert(n.clone(), file.vector(&n).unwrap());
        }
    }
    f
}

#[test]
fn loads_a_gguf_file_or_its_directory() {
    let dir = std::env::temp_dir().join(format!("tachyon-glimmer-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = tachyon_model::muse_glimmer::fixture::write_tiny_gguf(&dir, 5).unwrap();
    let ids = tokens(26, 8);
    let f = fixture_of(&GlimmerFile::open(&path).unwrap());
    let truth = plain_logits(&f, &ids).pop().unwrap();
    for p in [&path, &dir] {
        let mut g = PortableGraph::load(p, "cpu").unwrap();
        assert_eq!(g.shape().family, "muse_glimmer");
        g.set_prefill_chunk(10);
        let got = g.prefill(&ids).unwrap();
        assert!(max_diff(&got, &truth) < 1e-3, "{}", max_diff(&got, &truth));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
