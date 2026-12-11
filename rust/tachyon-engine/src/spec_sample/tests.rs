//! Speculative sampling against exact distributions: a toy target whose
//! logits are a function of the history, drafted with deterministic,
//! mismatched, exact and off-support drafts; the first `L` emitted tokens must
//! follow the autoregressive product of the sampler's distributions
//! (chi-square over every sequence).

use std::collections::HashMap;

use super::*;

pub(crate) const V: usize = 5;
pub(crate) const L: usize = 3;

pub(crate) fn params() -> SampleParams {
    SampleParams {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.9,
        min_p: 0.0,
        seed: Some(1),
        vocab: V,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        history: false,
    }
}

fn mix(history: &[u32], salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ salt;
    for &t in history {
        h = (h ^ t as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The toy target's logits after `history`, in `[-2, 2)`.
pub(crate) fn target_logits(history: &[u32]) -> Vec<f32> {
    let mut h = mix(history, 7);
    (0..V)
        .map(|_| {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((h >> 40) % 4000) as f32 / 1000.0 - 2.0
        })
        .collect()
}

/// Another function of the history: the draft's logits.
pub(crate) fn draft_logits(history: &[u32]) -> Vec<f32> {
    let mut h = mix(history, 99);
    (0..V)
        .map(|_| {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((h >> 40) % 3000) as f32 / 1000.0 - 1.5
        })
        .collect()
}

/// The sampler's distribution after `history` with `counts` drawn.
pub(crate) fn target_dist(history: &[u32], counts: &HashMap<u32, u32>, p: &SampleParams) -> Dist {
    let ids: Vec<u32> = (0..V as u32).collect();
    let pen: Vec<f32> = ids
        .iter()
        .map(|t| {
            let c = counts.get(t).copied().unwrap_or(0);
            p.presence_penalty * (c > 0) as u8 as f32 + p.frequency_penalty * c as f32
        })
        .collect();
    dist_from_topk(
        &host_topk(&target_logits(history), p, Some((&ids, &pen))),
        p,
    )
}

#[derive(Clone, Copy)]
enum Draft {
    /// The argmax of the draft logits, a point mass.
    Point,
    /// Softmax of the draft logits at temperature 1.3 over the whole vocab.
    Mismatched,
    /// The target's own distribution (every proposal is accepted).
    Exact,
    /// Mass on tokens the target's top-k never keeps.
    OffSupport,
}

pub(crate) fn softmax(x: &[f32], t: f64) -> Vec<f64> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let w: Vec<f64> = x.iter().map(|&v| ((v as f64 - m) / t).exp()).collect();
    let s: f64 = w.iter().sum();
    w.into_iter().map(|v| v / s).collect()
}

/// One proposal after `history` and its draft distribution.
fn propose(
    draft: Draft,
    history: &[u32],
    counts: &HashMap<u32, u32>,
    p: &SampleParams,
    rng: &mut Rng,
) -> (u32, DraftDist) {
    let ids: Vec<u32> = (0..V as u32).collect();
    match draft {
        Draft::Point => {
            let x = draft_logits(history);
            let best = (0..V).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32;
            (best, DraftDist::Point)
        }
        Draft::Mismatched => {
            let d = Dist {
                ids,
                probs: softmax(&draft_logits(history), 1.3),
            };
            (d.sample(rng.uniform()), DraftDist::Dist(d))
        }
        Draft::Exact => {
            let d = target_dist(history, counts, p);
            (d.sample(rng.uniform()), DraftDist::Dist(d))
        }
        Draft::OffSupport => {
            // Half the mass on the target's least likely token (outside its
            // top-k of 4 over 5), half on its best.
            let row = target_logits(history);
            let worst = (0..V).min_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u32;
            let best = (0..V).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u32;
            let d = Dist {
                ids: vec![worst, best],
                probs: vec![0.5, 0.5],
            };
            (d.sample(rng.uniform()), DraftDist::Dist(d))
        }
    }
}

type AcceptFn = fn(&[u32], &[DraftDist], &[Dist], &mut Rng) -> (usize, u32);

/// The first `L` tokens of a drafted sampled run of `gamma` proposals a round.
/// Returns the tokens and how many rounds accepted every proposal of all
/// rounds.
fn drafted_run(
    draft: Draft,
    gamma: usize,
    p: SampleParams,
    seed: u64,
    accept_fn: AcceptFn,
) -> (Vec<u32>, usize, usize) {
    let prompt = [1u32, 3];
    let mut s = HostSampler::new(SampleParams {
        seed: Some(seed),
        ..p
    })
    .unwrap();
    let mut history = prompt.to_vec();
    let mut counts: HashMap<u32, u32> = HashMap::new();
    let first = target_dist(&history, &counts, &p).sample(s.rng().uniform());
    s.record(&[first]);
    *counts.entry(first).or_insert(0) += 1;
    history.push(first);
    let mut out = vec![first];
    let (mut full, mut rounds) = (0, 0);
    while out.len() < L {
        let next = *out.last().unwrap();
        let mut proposals = Vec::new();
        let mut q = Vec::new();
        let mut h = history.clone();
        let mut c = counts.clone();
        for _ in 0..gamma {
            let (x, d) = propose(draft, &h, &c, &p, s.rng());
            proposals.push(x);
            q.push(d);
            h.push(x);
            *c.entry(x).or_insert(0) += 1;
        }
        let mut ids = vec![next];
        ids.extend_from_slice(&proposals);
        let pen = s.rows_penalty(&ids);
        let rows: Vec<Dist> = (0..=gamma)
            .map(|j| {
                let mut hist = history.clone();
                hist.extend_from_slice(&proposals[..j]);
                let top = host_topk(
                    &target_logits(&hist),
                    &p,
                    pen.as_ref()
                        .map(|r| (r.ids.as_slice(), r.rows[j].as_slice())),
                );
                dist_from_topk(&top, &p)
            })
            .collect();
        let (a, y) = accept_fn(&proposals, &q, &rows, s.rng());
        rounds += 1;
        full += usize::from(a == gamma);
        let mut emitted = proposals[..a].to_vec();
        emitted.push(y);
        s.record(&emitted);
        for &t in &emitted {
            *counts.entry(t).or_insert(0) += 1;
            history.push(t);
            out.push(t);
        }
    }
    out.truncate(L);
    (out, full, rounds)
}

/// Exact probability of every length-`L` continuation of the toy prompt.
pub(crate) fn exact(p: &SampleParams) -> HashMap<Vec<u32>, f64> {
    let mut out = HashMap::new();
    let mut stack = vec![(vec![1u32, 3], Vec::<u32>::new(), 1.0f64)];
    while let Some((history, seq, prob)) = stack.pop() {
        if seq.len() == L {
            out.insert(seq, prob);
            continue;
        }
        let mut counts = HashMap::new();
        for &t in &seq {
            *counts.entry(t).or_insert(0u32) += 1;
        }
        let d = target_dist(&history, &counts, p);
        for (&t, &q) in d.ids.iter().zip(&d.probs) {
            let mut h = history.clone();
            h.push(t);
            let mut s = seq.clone();
            s.push(t);
            stack.push((h, s, prob * q));
        }
    }
    out
}

/// Pearson chi-square of `samples` against `expect` (cells under 5 expected
/// pooled) and its degrees of freedom. A sample outside the support panics.
pub(crate) fn chi_square(samples: &[Vec<u32>], expect: &HashMap<Vec<u32>, f64>) -> (f64, usize) {
    let n = samples.len() as f64;
    let mut seen: HashMap<&Vec<u32>, usize> = HashMap::new();
    for s in samples {
        assert!(
            expect.contains_key(s),
            "drew {s:?}, which has probability 0"
        );
        *seen.entry(s).or_insert(0) += 1;
    }
    let (mut chi, mut cells) = (0.0, 0usize);
    let (mut pool_e, mut pool_o) = (0.0, 0.0);
    for (seq, &p) in expect {
        let e = p * n;
        let o = seen.get(seq).copied().unwrap_or(0) as f64;
        if e < 5.0 {
            pool_e += e;
            pool_o += o;
        } else {
            chi += (o - e) * (o - e) / e;
            cells += 1;
        }
    }
    if pool_e > 0.0 {
        chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e.max(1e-9);
        cells += 1;
    }
    (chi, cells.saturating_sub(1))
}

/// Upper chi-square bound for `df` degrees of freedom at about p = 1e-6
/// (Wilson-Hilferty with z = 4.75).
pub(crate) fn critical(df: usize) -> f64 {
    let k = df as f64;
    let z = 4.75;
    k * (1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt()).powi(3)
}

fn check(draft: Draft, gamma: usize, p: SampleParams, n: usize) -> (f64, f64, f64) {
    let expect = exact(&p);
    let mut samples = Vec::with_capacity(n);
    let (mut full, mut rounds) = (0, 0);
    for seed in 0..n as u64 {
        let (s, f, r) = drafted_run(draft, gamma, p, seed * 7919 + 13, accept);
        samples.push(s);
        full += f;
        rounds += r;
    }
    let (chi, df) = chi_square(&samples, &expect);
    (chi, critical(df), full as f64 / rounds.max(1) as f64)
}

fn check_with(
    draft: Draft,
    gamma: usize,
    p: SampleParams,
    n: usize,
    f: AcceptFn,
) -> (f64, f64, f64, f64) {
    let expect = exact(&p);
    let mut samples = Vec::with_capacity(n);
    let (mut full, mut rounds) = (0, 0);
    let mut tokens = 0usize;
    for seed in 0..n as u64 {
        let (s, fl, r) = drafted_run(draft, gamma, p, seed * 7919 + 13, f);
        samples.push(s);
        full += fl;
        rounds += r;
        tokens += L;
    }
    let (chi, df) = chi_square(&samples, &expect);
    let _ = tokens;
    (
        chi,
        critical(df),
        full as f64 / rounds.max(1) as f64,
        rounds as f64 / n as f64,
    )
}

#[test]
fn block_verification_keeps_the_distribution() {
    let pen = SampleParams {
        presence_penalty: 0.7,
        frequency_penalty: 0.4,
        min_p: 0.05,
        ..params()
    };
    for (draft, gamma, p) in [
        (Draft::Point, 3, params()),
        (Draft::Mismatched, 1, params()),
        (Draft::Mismatched, 3, params()),
        (Draft::Exact, 3, params()),
        (Draft::OffSupport, 2, params()),
        (Draft::Mismatched, 3, pen),
        (Draft::Point, 3, pen),
    ] {
        let (chi, crit, _, _) = check_with(draft, gamma, p, 30_000, accept_block);
        assert!(chi < crit, "{gamma} chi-square {chi:.1} >= {crit:.1}");
    }
}

/// Block verification needs no more rounds than token-wise rejection for the
/// same tokens (it accepts at least as many proposals in expectation).
#[test]
fn block_verification_accepts_at_least_as_much() {
    for draft in [Draft::Mismatched, Draft::Point] {
        let (_, _, _, token) = check_with(draft, 3, params(), 30_000, accept);
        let (_, _, _, block) = check_with(draft, 3, params(), 30_000, accept_block);
        assert!(
            block <= token * 1.01,
            "rounds per run: block {block:.4} token {token:.4}"
        );
    }
}

#[test]
fn point_draft_keeps_the_distribution() {
    let (chi, crit, _) = check(Draft::Point, 3, params(), 30_000);
    assert!(chi < crit, "chi-square {chi:.1} >= {crit:.1}");
}

#[test]
fn mismatched_draft_keeps_the_distribution() {
    for gamma in [1, 3] {
        let (chi, crit, _) = check(Draft::Mismatched, gamma, params(), 30_000);
        assert!(
            chi < crit,
            "gamma {gamma}: chi-square {chi:.1} >= {crit:.1}"
        );
    }
}

#[test]
fn penalties_keep_the_distribution() {
    let p = SampleParams {
        presence_penalty: 0.7,
        frequency_penalty: 0.4,
        min_p: 0.05,
        ..params()
    };
    for draft in [Draft::Point, Draft::Mismatched, Draft::Exact] {
        let (chi, crit, _) = check(draft, 3, p, 30_000);
        assert!(chi < crit, "chi-square {chi:.1} >= {crit:.1}");
    }
}

#[test]
fn exact_draft_accepts_every_proposal() {
    let (chi, crit, full) = check(Draft::Exact, 3, params(), 20_000);
    assert!(chi < crit, "chi-square {chi:.1} >= {crit:.1}");
    assert!(full > 0.999, "full rounds {full}");
}

#[test]
fn off_support_draft_keeps_the_distribution() {
    let (chi, crit, _) = check(Draft::OffSupport, 2, params(), 30_000);
    assert!(chi < crit, "chi-square {chi:.1} >= {crit:.1}");
}

/// The test has power: resampling a rejection from `p` instead of the
/// residual over-weights the draft's tokens and is caught.
#[test]
fn a_wrong_residual_is_detected() {
    fn biased(proposals: &[u32], q: &[DraftDist], p: &[Dist], rng: &mut Rng) -> (usize, u32) {
        for (j, (&x, qj)) in proposals.iter().zip(q).enumerate() {
            let px = p[j].prob(x);
            let qx = match qj {
                DraftDist::Point => 1.0,
                DraftDist::Dist(d) => d.prob(x),
            };
            if !(qx > 0.0 && rng.uniform() * qx < px) {
                return (j, p[j].sample(rng.uniform()));
            }
        }
        let g = proposals.len();
        (g, p[g].sample(rng.uniform()))
    }
    let p = params();
    let expect = exact(&p);
    let samples: Vec<Vec<u32>> = (0..30_000u64)
        .map(|seed| drafted_run(Draft::Point, 3, p, seed * 7919 + 13, biased).0)
        .collect();
    let (chi, df) = chi_square(&samples, &expect);
    assert!(
        chi > 3.0 * critical(df),
        "chi-square {chi:.1}, critical {:.1}",
        critical(df)
    );
}

#[test]
fn dist_from_topk_follows_the_device_cuts() {
    // probs .5 .3 .15 .05 at t = 1.
    let top = TopK {
        ids: vec![1, 3, 0, 2],
        vals: [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect(),
    };
    let base = SampleParams {
        temperature: 1.0,
        top_k: 4,
        top_p: 1.0,
        ..params()
    };
    let support = |p: SampleParams| dist_from_topk(&top, &p).ids;
    assert_eq!(support(base), vec![1, 3, 0, 2]);
    assert_eq!(support(SampleParams { top_p: 0.7, ..base }), vec![1, 3]);
    assert_eq!(support(SampleParams { top_p: 0.9, ..base }), vec![1, 3, 0]);
    assert_eq!(
        support(SampleParams {
            min_p: 0.25,
            ..base
        }),
        vec![1, 3, 0]
    );
    assert_eq!(
        support(SampleParams {
            top_p: 0.0,
            min_p: 2.0,
            ..base
        }),
        vec![1]
    );
    let d = dist_from_topk(&top, &SampleParams { top_p: 0.9, ..base });
    assert!((d.prob(1) - 0.5 / 0.95).abs() < 1e-6);
}

#[test]
fn device_topk_matches_the_host_reference() {
    let vocab = 300;
    let width = 320;
    let rows = 3;
    let mut h = 12345u64;
    let logits: Vec<f32> = (0..rows * width)
        .map(|_| {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((h >> 33) % 100_000) as f32 / 10_000.0 - 5.0
        })
        .collect();
    let arr = MlxArray::from_f32(&[1, rows, width], &logits).unwrap();
    let p = SampleParams {
        temperature: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        seed: Some(3),
        vocab,
        presence_penalty: 1.5,
        frequency_penalty: 0.5,
        history: false,
    };
    let mut s = HostSampler::new(p).unwrap();
    // The strongest ids drawn already, plus proposals that change the rows.
    let row0 = &logits[..vocab];
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| row0[b].total_cmp(&row0[a]));
    s.record(&[order[0] as u32, order[0] as u32, order[3] as u32]);
    let ids = [order[0] as u32, order[1] as u32, order[1] as u32];
    let pen = s.rows_penalty(&ids).unwrap();
    let got = device_topk(&arr, &p, Some(&pen)).unwrap();
    for r in 0..rows {
        let want = host_topk(
            &logits[r * width..(r + 1) * width],
            &p,
            Some((&pen.ids, &pen.rows[r])),
        );
        assert_eq!(got[r].ids, want.ids, "row {r}");
        for (a, b) in got[r].vals.iter().zip(&want.vals) {
            assert!((a - b).abs() < 1e-5, "row {r}: {a} vs {b}");
        }
    }
    // Row 1 counts the first proposal once more than row 0, row 2 twice.
    let i = pen.ids.iter().position(|&t| t == order[1] as u32).unwrap();
    assert_eq!(pen.rows[0][i], 0.0);
    assert!((pen.rows[1][i] - 2.0).abs() < 1e-6);
    assert!((pen.rows[2][i] - 2.5).abs() < 1e-6);
}

#[test]
fn a_continued_device_sampler_keeps_the_counts() {
    let p = SampleParams {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        seed: Some(5),
        vocab: 2,
        presence_penalty: 0.0,
        frequency_penalty: 0.4,
        history: true,
    };
    let mut s = HostSampler::new(p).unwrap();
    s.record(&[0, 0]);
    let mut d = s.into_device().unwrap();
    // Logits 1.0 vs .5, token 0 drawn twice: .2 < .5, token 1 wins.
    let row = MlxArray::from_f32(&[1, 1, 2], &[1.0, 0.5]).unwrap();
    assert_eq!(d.draw(&row).unwrap().item_i32().unwrap(), 1);
}
