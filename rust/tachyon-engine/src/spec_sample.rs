//! Speculative sampling for drafted rounds of a sampled request (Leviathan et
//! al. 2023, Chen et al. 2023).
//!
//! A round verifies `[next, x1 .. xg]`; row `j` of the target gives `p_j`, the
//! distribution the device sampler ([`crate::sample`]) would draw the token
//! after `x_j` from (penalties from the counts with `x1 .. xj` drawn, then
//! temperature, top-k, min-p, top-p). Proposal `x_(j+1)` was drawn from the
//! draft's `q_j`; it is accepted with probability `min(1, p_j(x) / q_j(x))`.
//! The first rejection draws from `norm(max(0, p_j - q_j))` and ends the round;
//! when every proposal is accepted the last row's `p_g` gives the bonus. The
//! emitted tokens are distributed exactly as plain sampling's, whatever the
//! draft (a deterministic proposal is a point mass `q`).
//!
//! Only the top-k of each row leaves the device ([`device_topk`]): the sampler
//! never draws outside it, so the host holds every `p_j` exactly. A request
//! without a top-k cut (or a wider one than [`MAX_TOP_K`]) is not drafted.
//!
//! The draws use a host PRNG seeded from the request, so a drafted run is
//! reproducible for a seed but not the same text as a plain sampled run.

use std::collections::HashMap;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use crate::sample::{DeviceSampler, SampleParams};

type R<T> = Result<T, Error>;

/// Widest top-k a drafted sampled request may use.
pub const MAX_TOP_K: usize = 256;

/// Whether rounds can draw for `p` exactly: a positive temperature and a
/// top-k cut of at most [`MAX_TOP_K`].
pub fn drafting_supported(p: &SampleParams) -> bool {
    p.temperature > 0.0 && p.top_k >= 1 && p.top_k <= MAX_TOP_K
}

/// SplitMix64: the host draws of a drafted sampled request.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// A row's top-k after penalties and temperature, best first: token ids and
/// their scaled logits.
#[derive(Clone, Debug, PartialEq)]
pub struct TopK {
    pub ids: Vec<u32>,
    pub vals: Vec<f32>,
}

/// A distribution over a finite support (probabilities sum to 1).
#[derive(Clone, Debug, PartialEq)]
pub struct Dist {
    pub ids: Vec<u32>,
    pub probs: Vec<f64>,
}

impl Dist {
    pub fn prob(&self, t: u32) -> f64 {
        self.ids
            .iter()
            .zip(&self.probs)
            .filter(|(i, _)| **i == t)
            .map(|(_, p)| *p)
            .sum()
    }

    /// The token at `u` (in `[0, 1)`) of the cumulative distribution.
    pub fn sample(&self, u: f64) -> u32 {
        let mut acc = 0.0;
        for (&t, &p) in self.ids.iter().zip(&self.probs) {
            acc += p;
            if u < acc {
                return t;
            }
        }
        // Rounding left `acc` a hair under 1: the last token with mass.
        self.ids
            .iter()
            .zip(&self.probs)
            .rev()
            .find(|(_, p)| **p > 0.0)
            .map(|(t, _)| *t)
            .unwrap_or(self.ids[0])
    }

    /// Probabilities `w / sum(w)`; `None` when nothing has mass.
    fn normalized(ids: Vec<u32>, w: Vec<f64>) -> Option<Self> {
        let sum: f64 = w.iter().sum();
        if !(sum > 0.0) || !sum.is_finite() {
            return None;
        }
        Some(Self {
            ids,
            probs: w.into_iter().map(|v| v / sum).collect(),
        })
    }
}

/// How a proposal was drawn.
#[derive(Clone, Debug, PartialEq)]
pub enum DraftDist {
    /// Deterministically (a greedy draft or a copy): a point mass.
    Point,
    /// From this distribution.
    Dist(Dist),
}

/// The sampler's distribution over a row's top-k, as
/// [`crate::sample::sample_row_penalized`] draws: softmax over the top-k, keep
/// the tokens at least `min_p` times the best and those whose cumulative
/// probability before them is below `top_p`, renormalize.
pub fn dist_from_topk(top: &TopK, p: &SampleParams) -> Dist {
    let best = top.vals[0] as f64;
    let w: Vec<f64> = top.vals.iter().map(|&v| (v as f64 - best).exp()).collect();
    let sum: f64 = w.iter().sum();
    let probs: Vec<f64> = w.iter().map(|v| v / sum).collect();
    let top_p = (p.top_p.max(f32::MIN_POSITIVE)) as f64;
    let min_p = p.min_p.min(1.0) as f64;
    let mut before = 0.0;
    let mut ids = Vec::with_capacity(probs.len());
    let mut kept = Vec::with_capacity(probs.len());
    for (i, &q) in probs.iter().enumerate() {
        let in_p = top_p >= 1.0 || before < top_p;
        let in_min = min_p <= 0.0 || q >= probs[0] * min_p;
        before += q;
        if in_p && in_min {
            ids.push(top.ids[i]);
            kept.push(w[i]);
        }
    }
    Dist::normalized(ids, kept).expect("the best token is always kept")
}

/// `norm(max(0, p - q))`: what a rejected proposal resamples from. Falls back
/// to `p` when rounding leaves it no mass.
pub fn residual(p: &Dist, q: &DraftDist, rejected: u32) -> Dist {
    let w: Vec<f64> = match q {
        DraftDist::Point => p
            .ids
            .iter()
            .zip(&p.probs)
            .map(|(&t, &v)| if t == rejected { 0.0 } else { v })
            .collect(),
        DraftDist::Dist(q) => p
            .ids
            .iter()
            .zip(&p.probs)
            .map(|(&t, &v)| (v - q.prob(t)).max(0.0))
            .collect(),
    };
    Dist::normalized(p.ids.clone(), w).unwrap_or_else(|| p.clone())
}

/// Speculative sampling over one round: `proposals[j]` was drawn from `q[j]`,
/// `p[j]` is the target's distribution after `proposals[..j]` (`p` holds one
/// row more than `proposals`). Returns how many proposals are accepted and
/// the token drawn after them.
pub fn accept(proposals: &[u32], q: &[DraftDist], p: &[Dist], rng: &mut Rng) -> (usize, u32) {
    debug_assert_eq!(proposals.len(), q.len());
    debug_assert_eq!(p.len(), proposals.len() + 1);
    for (j, (&x, qj)) in proposals.iter().zip(q).enumerate() {
        let px = p[j].prob(x);
        let qx = match qj {
            DraftDist::Point => 1.0,
            DraftDist::Dist(d) => d.prob(x),
        };
        let u = rng.uniform();
        if !(qx > 0.0 && u * qx < px) {
            let r = residual(&p[j], qj, x);
            return (j, r.sample(rng.uniform()));
        }
    }
    let g = proposals.len();
    (g, p[g].sample(rng.uniform()))
}

fn draft_prob(q: &DraftDist, x: u32) -> f64 {
    match q {
        DraftDist::Point => 1.0,
        DraftDist::Dist(d) => d.prob(x),
    }
}

/// `sum_x max(w p(x) - q(x), 0)` and the distribution it normalizes, `q` the
/// draft's distribution of the proposal `x` (a point mass at it for `Point`).
fn weighted_residual(p: &Dist, q: &DraftDist, x: u32, w: f64) -> (f64, Vec<f64>) {
    let r: Vec<f64> = p
        .ids
        .iter()
        .zip(&p.probs)
        .map(|(&t, &v)| {
            let qt = match q {
                DraftDist::Point => f64::from(u8::from(t == x)),
                DraftDist::Dist(d) => d.prob(t),
            };
            (w * v - qt).max(0.0)
        })
        .collect();
    (r.iter().sum(), r)
}

/// Block verification (Sun et al. 2024, "Block Verification Accelerates
/// Speculative Decoding"): the same contract as [`accept`] (lossless for any
/// draft), but the block is judged as a whole, so it accepts at least as many
/// proposals on average. With weights `w_0 = 1`,
/// `w_i = min(w_(i-1) p_(i-1)(x_i) / q_(i-1)(x_i), 1)`, position `i < g`
/// passes with probability `h_i = s_i / (s_i + 1 - w_i)`, `s_i` the mass of
/// `max(w_i p_i - q_i, 0)`, and `g` with `w_g`; the last passing position
/// `tau` is accepted and the next token drawn from `p_g` (`tau = g`) or from
/// `norm(max(w_tau p_tau - q_tau, 0))`.
pub fn accept_block(proposals: &[u32], q: &[DraftDist], p: &[Dist], rng: &mut Rng) -> (usize, u32) {
    debug_assert_eq!(proposals.len(), q.len());
    debug_assert_eq!(p.len(), proposals.len() + 1);
    let g = proposals.len();
    let mut w = vec![1.0f64; g + 1];
    let mut tau = 0;
    for i in 1..=g {
        let x = proposals[i - 1];
        let qx = draft_prob(&q[i - 1], x);
        w[i] = if qx > 0.0 {
            (w[i - 1] * p[i - 1].prob(x) / qx).min(1.0)
        } else {
            0.0
        };
        let h = if i == g {
            w[i]
        } else {
            let (s, _) = weighted_residual(&p[i], &q[i], proposals[i], w[i]);
            let d = s + 1.0 - w[i];
            if d > 0.0 { s / d } else { 0.0 }
        };
        if rng.uniform() < h {
            tau = i;
        }
        if w[i] == 0.0 {
            break;
        }
    }
    if tau == g {
        return (g, p[g].sample(rng.uniform()));
    }
    let (_, r) = weighted_residual(&p[tau], &q[tau], proposals[tau], w[tau]);
    let next = Dist::normalized(p[tau].ids.clone(), r)
        .unwrap_or_else(|| p[tau].clone())
        .sample(rng.uniform());
    (tau, next)
}

/// Which acceptance rule a sampled round uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verify {
    /// [`accept`]: token by token.
    Token,
    /// [`accept_block`] (SGLang `--speculative-use-block-verification`).
    Block,
}

impl Verify {
    /// `TACHYON_DFLASH_VERIFY` = `block` (default) | `token`.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        match get("TACHYON_DFLASH_VERIFY").as_deref().map(str::trim) {
            Some("token") => Self::Token,
            _ => Self::Block,
        }
    }

    pub fn accept(
        self,
        proposals: &[u32],
        q: &[DraftDist],
        p: &[Dist],
        rng: &mut Rng,
    ) -> (usize, u32) {
        match self {
            Self::Token => accept(proposals, q, p, rng),
            Self::Block => accept_block(proposals, q, p, rng),
        }
    }
}

/// Per-row penalties of a verification: `rows[j][i]` is subtracted from the
/// logit of `ids[i]` in row `j`.
#[derive(Clone, Debug, PartialEq)]
pub struct RowPenalty {
    pub ids: Vec<u32>,
    pub rows: Vec<Vec<f32>>,
}

/// The host side of a drafted sampled request: its parameters, PRNG and the
/// counts of the tokens drawn so far (for the penalties).
pub struct HostSampler {
    params: SampleParams,
    rng: Rng,
    counts: HashMap<u32, u32>,
}

impl HostSampler {
    pub fn new(params: SampleParams) -> R<Self> {
        if !drafting_supported(&params) {
            return Err(Error::InvalidConfig(format!(
                "drafted sampling needs t > 0 and 1 <= top_k <= {MAX_TOP_K}"
            )));
        }
        let seed = params.seed.unwrap_or_else(crate::sample::fresh_seed);
        Ok(Self {
            params,
            rng: Rng::new(seed ^ 0xD1F1_A5A3_5A3D_0001),
            counts: HashMap::new(),
        })
    }

    pub fn params(&self) -> &SampleParams {
        &self.params
    }

    pub fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }

    fn counting(&self) -> bool {
        self.params.history || self.penalized()
    }

    fn penalized(&self) -> bool {
        self.params.presence_penalty != 0.0 || self.params.frequency_penalty != 0.0
    }

    /// See [`DeviceSampler::set_penalties`].
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) {
        self.params.presence_penalty = presence;
        self.params.frequency_penalty = frequency;
    }

    /// Count drawn `tokens` (when counting).
    pub fn record(&mut self, tokens: &[u32]) {
        if !self.counting() {
            return;
        }
        for &t in tokens {
            *self.counts.entry(t).or_insert(0) += 1;
        }
    }

    fn penalty(&self, count: u32) -> f32 {
        let c = count as f32;
        let seen = if count > 0 { 1.0 } else { 0.0 };
        self.params.presence_penalty * seen + self.params.frequency_penalty * c
    }

    /// The penalties of the rows verifying `ids` (`[next, x1 .. xg]`): row `j`
    /// sees the counts with `x1 .. xj` drawn. `None` without penalties.
    pub fn rows_penalty(&self, ids: &[u32]) -> Option<RowPenalty> {
        if !self.penalized() {
            return None;
        }
        let vocab = self.params.vocab;
        let mut tokens: Vec<u32> = self
            .counts
            .keys()
            .copied()
            .filter(|&t| (t as usize) < vocab)
            .collect();
        for &t in ids.iter().skip(1) {
            if (t as usize) < vocab && !tokens.contains(&t) && !self.counts.contains_key(&t) {
                tokens.push(t);
            }
        }
        if tokens.is_empty() {
            return None;
        }
        tokens.sort_unstable();
        let mut extra: HashMap<u32, u32> = HashMap::new();
        let mut rows = Vec::with_capacity(ids.len());
        for j in 0..ids.len() {
            if j > 0 {
                *extra.entry(ids[j]).or_insert(0) += 1;
            }
            rows.push(
                tokens
                    .iter()
                    .map(|t| {
                        let c = self.counts.get(t).copied().unwrap_or(0)
                            + extra.get(t).copied().unwrap_or(0);
                        self.penalty(c)
                    })
                    .collect(),
            );
        }
        Some(RowPenalty { ids: tokens, rows })
    }

    /// A device sampler that continues this request: same parameters, the
    /// counts so far, a key from this PRNG.
    pub fn into_device(mut self) -> R<DeviceSampler> {
        let seed = self.rng.next_u64();
        let counts: Vec<(u32, f32)> = self.counts.iter().map(|(&t, &c)| (t, c as f32)).collect();
        DeviceSampler::continued(
            SampleParams {
                seed: Some(seed),
                ..self.params
            },
            counts,
        )
    }
}

/// The top-k of every row of `logits` (`[1, n, W]`) as the device sampler
/// sees it: the first `vocab` ids, minus `penalty`, over the temperature,
/// best first. One evaluation, `n * k` ids and values read back.
pub fn device_topk(
    logits: &MlxArray,
    p: &SampleParams,
    penalty: Option<&RowPenalty>,
) -> R<Vec<TopK>> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 {
        return Err(Error::Mlx(format!("expected [1, S, vocab], got {shape:?}")));
    }
    let (n, total) = (shape[1], shape[2]);
    let width = total.min(p.vocab.max(1));
    let k = p.top_k.clamp(1, width);
    let mut x = logits
        .reshape(&[n as i64, total as i64])?
        .slice(&[0, 0], &[n as i32, width as i32], &[1, 1])?
        .astype(DType::F32)?;
    if let Some(pen) = penalty {
        let m = pen.ids.len();
        if pen.rows.len() != n {
            return Err(Error::InvalidConfig(format!(
                "penalty rows {} for {n} logits rows",
                pen.rows.len()
            )));
        }
        let idx: Vec<i32> = (0..n)
            .flat_map(|_| pen.ids.iter().map(|&t| t as i32))
            .collect();
        let idx = MlxArray::from_bytes(&[n, m], DType::I32, &i32_bytes(&idx))?;
        let vals: Vec<f32> = pen.rows.iter().flatten().copied().collect();
        let vals = MlxArray::from_f32(&[n, m], &vals)?;
        let now = x.take_along_axis(&idx, 1)?.subtract(&vals)?;
        x = x.put_along_axis(&idx, &now, 1)?;
    }
    let x = x.multiply_scalar(1.0 / p.temperature.max(1e-6))?;
    let head = if k < width {
        x.negative()?.argpartition(k as i32 - 1, 1)?.slice(
            &[0, 0],
            &[n as i32, k as i32],
            &[1, 1],
        )?
    } else {
        x.negative()?.argsort(1)?
    };
    let vals = x.take_along_axis(&head, 1)?;
    let order = vals.negative()?.argsort(1)?;
    let ids = head.take_along_axis(&order, 1)?.astype(DType::I32)?;
    let vals = vals.take_along_axis(&order, 1)?;
    tachyon_mlx::eval(&[ids.clone(), vals.clone()])?;
    let ids = ids.to_vec_i32()?;
    let vals = vals.to_vec_f32()?;
    Ok((0..n)
        .map(|r| TopK {
            ids: ids[r * k..(r + 1) * k].iter().map(|&v| v as u32).collect(),
            vals: vals[r * k..(r + 1) * k].to_vec(),
        })
        .collect())
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// [`device_topk`] of one row on the host (the reference of the tests and of
/// toy targets): `penalty` is `(ids, amounts)` for this row.
pub fn host_topk(row: &[f32], p: &SampleParams, penalty: Option<(&[u32], &[f32])>) -> TopK {
    let width = row.len().min(p.vocab.max(1));
    let mut x: Vec<f32> = row[..width].to_vec();
    if let Some((ids, amounts)) = penalty {
        for (&t, &a) in ids.iter().zip(amounts) {
            if (t as usize) < width {
                x[t as usize] -= a;
            }
        }
    }
    let inv = 1.0 / p.temperature.max(1e-6);
    let mut order: Vec<usize> = (0..width).collect();
    order.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    order.truncate(p.top_k.clamp(1, width));
    TopK {
        ids: order.iter().map(|&i| i as u32).collect(),
        vals: order.iter().map(|&i| x[i] * inv).collect(),
    }
}

#[cfg(test)]
pub(crate) mod tests;
