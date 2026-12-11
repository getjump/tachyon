//! Rounds of a sampled request: the draft's proposals are drawn (or taken
//! greedily), the target's rows give the sampler's distributions, and
//! speculative sampling ([`crate::spec_sample`]) decides what is emitted.

use std::time::Instant;

use tachyon_model::qwen4::Proposal;
use tachyon_model::qwen4::dflash::pick_confidence;

use super::*;

/// How a sampled request's proposals come out of the DFlash selector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftSampling {
    /// The greedy walk, as greedy rounds propose (a point-mass draft).
    Point,
    /// A walk drawn from the selector's transition scores: slot `e` draws
    /// from the softmax of its top-k scores after the previous draw, at the
    /// request's temperature (or `temperature` when set).
    Walk { temperature: Option<f32> },
}

impl DraftSampling {
    /// `TACHYON_DFLASH_SAMPLE_DRAFT` = `walk` (default) | `point`, and
    /// `TACHYON_DFLASH_DRAFT_T` for the walk's own temperature.
    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        match get("TACHYON_DFLASH_SAMPLE_DRAFT").as_deref().map(str::trim) {
            Some("point") => Self::Point,
            _ => Self::Walk {
                temperature: get("TACHYON_DFLASH_DRAFT_T")
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|t| *t > 0.0),
            },
        }
    }

    /// The proposals of `proposal` for a request sampled at `temperature`,
    /// their draft distributions and confidences.
    pub fn draw(
        &self,
        proposal: &Proposal,
        temperature: f32,
        rng: &mut Rng,
    ) -> (Vec<u32>, Vec<DraftDist>, Vec<f32>) {
        let t = match self {
            Self::Point => {
                let n = proposal.tokens.len();
                return (
                    proposal.tokens.clone(),
                    vec![DraftDist::Point; n],
                    proposal.confidence.clone(),
                );
            }
            Self::Walk { temperature: own } => own.unwrap_or(temperature).max(1e-3) as f64,
        };
        let slots = proposal.candidates.len();
        let k = proposal.candidates.first().map_or(0, Vec::len);
        let mut tokens = Vec::with_capacity(slots);
        let mut q = Vec::with_capacity(slots);
        let mut picks = Vec::with_capacity(slots);
        let mut prev = 0usize;
        for e in 0..slots {
            let base = e * k * k + prev * k;
            let row = &proposal.scores[base..base + k];
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let w: Vec<f64> = row.iter().map(|&v| ((v as f64 - top) / t).exp()).collect();
            let sum: f64 = w.iter().sum();
            let dist = crate::spec_sample::Dist {
                ids: proposal.candidates[e].clone(),
                probs: w.iter().map(|v| v / sum).collect(),
            };
            let u = rng.uniform();
            let mut acc = 0.0;
            let mut pick = k - 1;
            for (i, p) in dist.probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    pick = i;
                    break;
                }
            }
            tokens.push(dist.ids[pick]);
            q.push(DraftDist::Dist(dist));
            picks.push(pick);
            prev = pick;
        }
        let confidence = pick_confidence(&proposal.scores, &picks, slots, k);
        (tokens, q, confidence)
    }
}

/// [`run_round_with`] for a sampled request: the proposals come from
/// [`RoundDraft::propose_sampled`] (or a copy, a point mass), the target's
/// rows from [`RoundTarget::verify_topk`] with `sampler`'s penalties, and
/// `verify` ([`Verify`]) picks the emitted tokens, which `sampler` then counts.
pub fn run_sampled_round<T: RoundTarget, D: RoundDraft<T::Aux>>(
    policy: &mut RoundPolicy,
    target: &mut T,
    draft: &mut D,
    sampler: &mut HostSampler,
    verify: Verify,
    next: u32,
    stats: &mut PositionStats,
    timing: &mut RoundTiming,
) -> R<Vec<u32>> {
    let t0 = Instant::now();
    let params = *sampler.params();
    let (width, copy) = match policy.begin(next) {
        Plan::Plain => {
            let penalty = sampler.rows_penalty(&[next]);
            let (top, aux) = target.plain_topk(next, &params, penalty.as_ref())?;
            draft.defer(&aux)?;
            let token = dist_from_topk(&top, &params).sample(sampler.rng().uniform());
            sampler.record(&[token]);
            timing.verify += t0.elapsed();
            policy.after_plain(t0.elapsed().as_secs_f64());
            return Ok(vec![token]);
        }
        Plan::Round { width, copy } => (width, copy),
    };
    let copied = copy.is_some();
    let (mut proposals, mut q) = match copy {
        Some(chain) => {
            let n = chain.len();
            (chain, vec![DraftDist::Point; n])
        }
        None => {
            let (mut proposals, q) =
                draft.propose_sampled(next, params.temperature, sampler.rng())?;
            policy.cut(&mut proposals, draft.confidence());
            (proposals, q)
        }
    };
    proposals.truncate(width.saturating_sub(1));
    q.truncate(proposals.len());
    let gamma = proposals.len();
    let t1 = Instant::now();
    let mut ids = Vec::with_capacity(gamma + 1);
    ids.push(next);
    ids.extend_from_slice(&proposals);
    let penalty = sampler.rows_penalty(&ids);
    let (tops, aux) = target.verify_topk(&ids, &params, penalty.as_ref())?;
    if tops.len() != ids.len() {
        return Err(Error::Mlx(format!(
            "verification returned {} rows for {} ids",
            tops.len(),
            ids.len()
        )));
    }
    let t2 = Instant::now();
    let dists: Vec<_> = tops.iter().map(|t| dist_from_topk(t, &params)).collect();
    let (accepted, last) = verify.accept(&proposals, &q, &dists, sampler.rng());
    let keep = accepted + 1;
    target.keep(keep)?;
    draft.append(&target.trim(&aux, keep)?)?;
    if gamma > 0 {
        stats.record(gamma, accepted);
    }
    let mut emitted = proposals[..accepted].to_vec();
    emitted.push(last);
    sampler.record(&emitted);
    timing.draft += t1 - t0;
    timing.verify += t2 - t1;
    timing.commit += t2.elapsed();
    policy.after_round(&proposals, accepted, copied, t0.elapsed().as_secs_f64());
    Ok(emitted)
}
