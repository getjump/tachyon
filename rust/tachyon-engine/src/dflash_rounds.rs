//! DFlash 2 block speculation, next to MTP.
//!
//! A round starts when the caller passes `next`, the greedy token the
//! previous round (or the prefill) emitted, at position `n`. The draft
//! ([`Dflash`]) proposes a block after it from its context of committed
//! target rows; the target verifies `[next, p1 .. p(w-1)]` in one call
//! ([`Model::verify`] on the fused path, the exact K-row op-path
//! [`Model::verify_rows`] with replay rollback otherwise); the longest prefix
//! of proposals equal to the target's greedy
//! tokens is accepted and the target's token after it is the bonus. The main
//! cache keeps `next` and the accepted proposals, and the target rows the
//! verification captured for those positions become the draft's next context.
//!
//! The round logic ([`run_round`]) is generic over a [`RoundTarget`] and a
//! [`RoundDraft`], so it is tested with a toy target; [`DflashRounds`] binds
//! it to a [`Model`] and a [`Dflash`].
//!
//! Greedy output is plain greedy decoding's whenever the verification is
//! (the bench's gate, `TACHYON_ROWS_PAD=8`).
//!
//! What a round verifies and when it falls back to plain steps is the
//! [`RoundPolicy`] (`policy.rs`); with no switch set it is the fixed-width round.
//!
//! The captures are recorded on both layer stacks: the op-by-op layers and the
//! fused Metal kernels ([`Model::verify`] with its `partial` caches for the
//! keep). A fused model verifies on the fused path, any other
//! on the op path ([`Block::run`]).

use std::path::Path;
use std::time::Instant;

use tachyon_core::Error;
use tachyon_model::qwen4::{Cache, Dflash, DflashCache, Model, Mtp, argmax_rows, capture_aux};

use crate::mtp_rounds::{Block, MtpRounds, RoundTiming, leading_rows};
use crate::sample::SampleParams;
use crate::spec::{PositionStats, prefix_accept};
use crate::spec_sample::{
    DraftDist, HostSampler, Rng, RowPenalty, TopK, Verify, device_topk, dist_from_topk,
};

mod policy;
mod sampled;
pub use policy::{
    CopyConfig, DEFAULT_COST, GiveUp, Plan, PolicyConfig, PolicyCounters, RoundPolicy,
};
pub use sampled::{DraftSampling, run_sampled_round};

type R<T> = Result<T, Error>;

/// Verification width (`next` plus proposals): `TACHYON_DFLASH_WIDTH`, else
/// the draft's block (8 for the RadixArk draft), between 2 and the block.
pub fn dflash_width(block: usize) -> usize {
    dflash_width_from(&|k| std::env::var(k).ok(), block)
}

/// [`dflash_width`] over a lookup.
pub fn dflash_width_from(get: &dyn Fn(&str) -> Option<String>, block: usize) -> usize {
    get("TACHYON_DFLASH_WIDTH")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(block)
        .clamp(2, block.max(2))
}

/// The verifying side of a round.
pub trait RoundTarget {
    /// The rows captured for the draft's context, one per verified position.
    type Aux;

    /// Run `ids` as consecutive positions after the committed ones: the
    /// greedy token after each row, and the captured rows. Afterwards the
    /// target holds all `ids.len()` positions.
    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)>;

    /// Shorten the target to the first `keep` positions of the last
    /// [`Self::verify`] (`1 <= keep <=` what it holds).
    fn keep(&mut self, keep: usize) -> R<()>;

    /// The first `keep` rows of `aux`.
    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux>;

    /// One plain step for `token`: the greedy token after it and its captured
    /// row; the target then holds `token`. Verifying `token` alone by default.
    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        let (greedy, aux) = self.verify(&[token])?;
        Ok((greedy[0], aux))
    }

    /// [`Self::verify`] for a sampled request: each row's top-k as the
    /// sampler `p` sees it, after the row's `penalty`.
    fn verify_topk(
        &mut self,
        _ids: &[u32],
        _p: &SampleParams,
        _penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Self::Aux)> {
        Err(Error::InvalidConfig(
            "this target has no sampled verification".into(),
        ))
    }

    /// [`Self::plain`] for a sampled request.
    fn plain_topk(
        &mut self,
        token: u32,
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(TopK, Self::Aux)> {
        let (mut top, aux) = self.verify_topk(&[token], p, penalty)?;
        Ok((top.swap_remove(0), aux))
    }
}

/// The drafting side of a round.
pub trait RoundDraft<A> {
    /// Committed positions the draft's context covers.
    fn context_len(&self) -> usize;

    /// Up to `block - 1` proposals after `anchor`.
    fn propose(&mut self, anchor: u32) -> R<Vec<u32>>;

    /// Add the next committed positions' captured rows to the context.
    fn append(&mut self, aux: &A) -> R<()>;

    /// The draft's confidence in each proposal of the last [`Self::propose`],
    /// in `0..=1`; empty when it has none.
    fn confidence(&self) -> &[f32] {
        &[]
    }

    /// [`Self::append`] that may wait until the next proposal (plain steps).
    fn defer(&mut self, aux: &A) -> R<()> {
        self.append(aux)
    }

    /// Proposals for a sampled request and the distribution each was drawn
    /// from; [`Self::confidence`] then describes them. By default the
    /// deterministic proposals of [`Self::propose`].
    fn propose_sampled(
        &mut self,
        anchor: u32,
        _temperature: f32,
        _rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        let proposals = self.propose(anchor)?;
        let q = vec![DraftDist::Point; proposals.len()];
        Ok((proposals, q))
    }
}

/// One round: propose, verify `[next, drafts]`, accept the longest matching
/// prefix, commit it in the target and the draft context. Returns the
/// emitted tokens (accepted proposals, then the bonus: at least one); the
/// target then holds `next` and every emitted token but the last.
pub fn run_round<T: RoundTarget, D: RoundDraft<T::Aux>>(
    width: usize,
    target: &mut T,
    draft: &mut D,
    next: u32,
    stats: &mut PositionStats,
    timing: &mut RoundTiming,
) -> R<Vec<u32>> {
    run_round_with(
        &mut RoundPolicy::fixed(width),
        target,
        draft,
        next,
        stats,
        timing,
    )
}

/// [`run_round`] as `policy` plans it: a plain step, or a round of the width
/// it chooses over the draft's proposals (cut by its confidence) or a copy.
pub fn run_round_with<T: RoundTarget, D: RoundDraft<T::Aux>>(
    policy: &mut RoundPolicy,
    target: &mut T,
    draft: &mut D,
    next: u32,
    stats: &mut PositionStats,
    timing: &mut RoundTiming,
) -> R<Vec<u32>> {
    let t0 = Instant::now();
    let (width, copy) = match policy.begin(next) {
        Plan::Plain => {
            let (greedy, aux) = target.plain(next)?;
            draft.defer(&aux)?;
            timing.verify += t0.elapsed();
            policy.after_plain(t0.elapsed().as_secs_f64());
            return Ok(vec![greedy]);
        }
        Plan::Round { width, copy } => (width, copy),
    };
    let copied = copy.is_some();
    let mut proposals = match copy {
        Some(chain) => chain,
        None => {
            let mut proposals = draft.propose(next)?;
            policy.cut(&mut proposals, draft.confidence());
            proposals
        }
    };
    proposals.truncate(width.saturating_sub(1));
    let gamma = proposals.len();
    let t1 = Instant::now();
    let mut ids = Vec::with_capacity(gamma + 1);
    ids.push(next);
    ids.extend_from_slice(&proposals);
    let (greedy, aux) = target.verify(&ids)?;
    if greedy.len() != ids.len() {
        return Err(Error::Mlx(format!(
            "verification returned {} tokens for {} rows",
            greedy.len(),
            ids.len()
        )));
    }
    let t2 = Instant::now();
    let accepted = prefix_accept(&proposals, &greedy[..gamma]);
    let keep = accepted + 1;
    target.keep(keep)?;
    draft.append(&target.trim(&aux, keep)?)?;
    if gamma > 0 {
        stats.record(gamma, accepted);
    }
    timing.draft += t1 - t0;
    timing.verify += t2 - t1;
    timing.commit += t2.elapsed();
    policy.after_round(&proposals, accepted, copied, t0.elapsed().as_secs_f64());
    Ok(greedy[..keep].to_vec())
}

/// [`Model`] and its [`Cache`] as a [`RoundTarget`]: the K-row op-path
/// verification with the draft's captures.
struct ModelTarget<'a> {
    model: &'a Model,
    cache: &'a mut Cache,
    capture: &'a [usize],
    /// The last verification and how many of its positions the cache holds.
    last: &'a mut Option<(Block, usize)>,
}

impl RoundTarget for ModelTarget<'_> {
    type Aux = tachyon_mlx::MlxArray;

    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)> {
        *self.last = None;
        let (block, aux) = capture_aux(self.capture, || Block::run(self.model, self.cache, ids))?;
        let greedy = argmax_rows(block.logits())?;
        *self.last = Some((block, ids.len()));
        Ok((greedy, aux))
    }

    fn keep(&mut self, keep: usize) -> R<()> {
        if let Some((block, held)) = self.last {
            if keep < *held {
                block.keep(self.model, self.cache, keep, *held)?;
                *held = keep;
            }
        }
        Ok(())
    }

    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux> {
        leading_rows(aux, keep)
    }

    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        *self.last = None;
        capture_aux(self.capture, || {
            let logits = self.model.forward_cached(self.cache, &[token])?;
            Ok(argmax_rows(&logits)?[0])
        })
    }

    fn verify_topk(
        &mut self,
        ids: &[u32],
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Self::Aux)> {
        *self.last = None;
        let (block, aux) = capture_aux(self.capture, || Block::run(self.model, self.cache, ids))?;
        let top = device_topk(block.logits(), p, penalty)?;
        *self.last = Some((block, ids.len()));
        Ok((top, aux))
    }

    fn plain_topk(
        &mut self,
        token: u32,
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(TopK, Self::Aux)> {
        *self.last = None;
        capture_aux(self.capture, || {
            let logits = self.model.forward_cached(self.cache, &[token])?;
            Ok(device_topk(&logits, p, penalty)?.swap_remove(0))
        })
    }
}

struct ModelDraft<'a> {
    draft: &'a Dflash,
    model: &'a Model,
    cache: &'a mut DflashCache,
    /// Rows of plain steps the context has not taken yet, and their count.
    pending: &'a mut Vec<tachyon_mlx::MlxArray>,
    pending_rows: &'a mut usize,
    confidence: &'a mut Vec<f32>,
    sampling: DraftSampling,
}

impl ModelDraft<'_> {
    fn flush(&mut self) -> R<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let rows: Vec<&tachyon_mlx::MlxArray> = self.pending.iter().collect();
        let all = tachyon_mlx::concatenate(&rows, 1)?;
        self.pending.clear();
        *self.pending_rows = 0;
        self.draft.append_context(self.cache, &all)
    }
}

impl RoundDraft<tachyon_mlx::MlxArray> for ModelDraft<'_> {
    fn context_len(&self) -> usize {
        self.cache.len + *self.pending_rows
    }

    fn propose(&mut self, anchor: u32) -> R<Vec<u32>> {
        self.flush()?;
        let proposal = self.draft.propose(self.model, self.cache, anchor)?;
        *self.confidence = proposal.confidence;
        Ok(proposal.tokens)
    }

    fn append(&mut self, aux: &tachyon_mlx::MlxArray) -> R<()> {
        self.flush()?;
        self.draft.append_context(self.cache, aux)
    }

    fn confidence(&self) -> &[f32] {
        self.confidence
    }

    fn defer(&mut self, aux: &tachyon_mlx::MlxArray) -> R<()> {
        *self.pending_rows += aux.shape()[1];
        self.pending.push(aux.clone());
        Ok(())
    }

    fn propose_sampled(
        &mut self,
        anchor: u32,
        temperature: f32,
        rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        self.flush()?;
        let proposal = self.draft.propose(self.model, self.cache, anchor)?;
        let (tokens, q, confidence) = self.sampling.draw(&proposal, temperature, rng);
        *self.confidence = confidence;
        Ok((tokens, q))
    }
}

/// DFlash 2 rounds over a [`Model`] and its [`Cache`], which the caller owns;
/// this holds the draft and its context.
pub struct DflashRounds {
    draft: Dflash,
    cache: DflashCache,
    capture: Vec<usize>,
    policy: RoundPolicy,
    ready: bool,
    stats: PositionStats,
    last: Option<(Block, usize)>,
    timing: RoundTiming,
    pending: Vec<tachyon_mlx::MlxArray>,
    pending_rows: usize,
    confidence: Vec<f32>,
    /// The request's sampler when it samples (`None`: greedy rounds).
    sampler: Option<HostSampler>,
    sampling: DraftSampling,
    verify: Verify,
}

impl DflashRounds {
    /// Rounds with the policy the environment selects ([`PolicyConfig::from_env`]).
    pub fn new(draft: Dflash) -> Self {
        let cfg = PolicyConfig::from_env(dflash_width(draft.cfg.block));
        Self::with_policy(draft, cfg)
    }

    pub fn with_policy(draft: Dflash, cfg: PolicyConfig) -> Self {
        let mut cfg = cfg;
        cfg.width = cfg.width.clamp(2, draft.cfg.block.max(2));
        let capture = draft.cfg.capture_layers();
        let cache = draft.new_cache();
        Self {
            draft,
            cache,
            capture,
            policy: RoundPolicy::new(cfg),
            ready: false,
            stats: PositionStats::new(1.0),
            last: None,
            timing: RoundTiming::default(),
            pending: Vec::new(),
            pending_rows: 0,
            confidence: Vec::new(),
            sampler: None,
            sampling: DraftSampling::from_env(),
            verify: Verify::from_lookup(&|k| std::env::var(k).ok()),
        }
    }

    /// How proposals of sampled requests are drawn.
    pub fn set_draft_sampling(&mut self, sampling: DraftSampling) {
        self.sampling = sampling;
    }

    /// The acceptance rule of sampled rounds.
    pub fn set_verify(&mut self, verify: Verify) {
        self.verify = verify;
    }

    /// Whether the rounds of the request now running sample.
    pub fn sampling(&self) -> bool {
        self.sampler.is_some()
    }

    /// Change the penalties of a sampled request's draws from the next round
    /// on; `false` when the request is greedy.
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) -> bool {
        match &mut self.sampler {
            Some(s) => {
                s.set_penalties(presence, frequency);
                true
            }
            None => false,
        }
    }

    /// The sampler of a sampled request, which stops drafting it.
    pub fn take_sampler(&mut self) -> Option<HostSampler> {
        self.sampler.take()
    }

    /// What the policy did since the last prefill.
    pub fn counters(&self) -> &PolicyCounters {
        self.policy.counters()
    }

    /// Load the draft in `dir` for `model`.
    pub fn load(dir: impl AsRef<Path>, model: &Model) -> R<Self> {
        Ok(Self::new(Dflash::load(dir, &model.cfg)?))
    }

    /// Proposals per round (the verification width minus `next`).
    pub fn gamma(&self) -> usize {
        self.policy.config().width - 1
    }

    pub fn set_width(&mut self, width: usize) {
        self.policy.set_width(width, self.draft.cfg.block);
    }

    pub fn stats(&self) -> &PositionStats {
        &self.stats
    }

    pub fn timing(&self) -> RoundTiming {
        self.timing
    }

    pub fn reset_stats(&mut self) {
        self.stats = PositionStats::new(1.0);
        self.timing = RoundTiming::default();
    }

    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn stop(&mut self) {
        self.ready = false;
        self.last = None;
    }

    /// [`Self::stop`] and forget the sampled request.
    fn stop_all(&mut self) {
        self.stop();
        self.sampler = None;
    }

    pub fn into_draft(self) -> Dflash {
        self.draft
    }

    /// Prefill `tokens` into a fresh `cache` in `chunk`-token pieces and the
    /// last token alone (the plain prefill's grid), capturing the draft's
    /// context for every prompt position as each piece finishes. Returns the
    /// first greedy token.
    pub fn prefill(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
    ) -> R<u32> {
        self.sampler = None;
        self.prefill_with(model, cache, tokens, chunk, |logits| {
            Ok(argmax_rows(logits)?[0])
        })
    }

    /// [`Self::prefill`] for a sampled request: the first token is drawn
    /// with `params`, and the rounds sample until the next prefill.
    pub fn prefill_sampled(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        params: &SampleParams,
    ) -> R<u32> {
        let mut sampler = HostSampler::new(*params)?;
        let first = self.prefill_with(model, cache, tokens, chunk, |logits| {
            let top = device_topk(logits, sampler.params(), None)?.swap_remove(0);
            let p = dist_from_topk(&top, sampler.params());
            Ok(p.sample(sampler.rng().uniform()))
        })?;
        sampler.record(&[first]);
        self.sampler = Some(sampler);
        Ok(first)
    }

    fn prefill_with(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        pick: impl FnOnce(&tachyon_mlx::MlxArray) -> R<u32>,
    ) -> R<u32> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        self.stop();
        *cache = model.new_cache();
        self.cache = self.draft.new_cache();
        self.pending.clear();
        self.pending_rows = 0;
        self.policy.reset(tokens);
        let head_len = tokens.len() - 1;
        let mut at = 0;
        while at < head_len {
            let end = (at + chunk.max(1)).min(head_len);
            let (_, aux) = capture_aux(&self.capture, || {
                model.forward_cached_last(cache, &tokens[at..end])
            })?;
            self.draft.append_context(&mut self.cache, &aux)?;
            at = end;
        }
        let (first, aux) = capture_aux(&self.capture, || {
            let logits = model.forward_cached(cache, &tokens[head_len..])?;
            pick(&logits)
        })?;
        self.draft.append_context(&mut self.cache, &aux)?;
        self.ready = true;
        Ok(first)
    }

    /// One round after the caller passed `next` ([`run_round`]).
    pub fn round(&mut self, model: &Model, cache: &mut Cache, next: u32) -> R<Vec<u32>> {
        if !self.ready {
            return Err(Error::InvalidConfig("DFlash round before prefill".into()));
        }
        if self.cache.len + self.pending_rows != cache.len {
            return Err(Error::InvalidConfig(format!(
                "draft context covers {} positions, the cache {}",
                self.cache.len + self.pending_rows,
                cache.len
            )));
        }
        let mut target = ModelTarget {
            model,
            cache,
            capture: &self.capture,
            last: &mut self.last,
        };
        let mut draft = ModelDraft {
            draft: &self.draft,
            model,
            cache: &mut self.cache,
            pending: &mut self.pending,
            pending_rows: &mut self.pending_rows,
            confidence: &mut self.confidence,
            sampling: self.sampling,
        };
        if let Some(sampler) = &mut self.sampler {
            return run_sampled_round(
                &mut self.policy,
                &mut target,
                &mut draft,
                sampler,
                self.verify,
                next,
                &mut self.stats,
                &mut self.timing,
            );
        }
        run_round_with(
            &mut self.policy,
            &mut target,
            &mut draft,
            next,
            &mut self.stats,
            &mut self.timing,
        )
    }

    /// Shorten the main cache to the first `keep` positions of the last
    /// round and stop drafting until the next [`Self::prefill`].
    pub fn settle(&mut self, model: &Model, cache: &mut Cache, keep: usize) -> R<()> {
        self.ready = false;
        if let Some((block, held)) = self.last.take() {
            if keep < held {
                block.keep(model, cache, keep, held)?;
            }
        }
        Ok(())
    }
}

/// The draft source of speculative rounds.
pub enum Drafter {
    Mtp(MtpRounds),
    Dflash(Box<DflashRounds>),
}

impl Drafter {
    pub fn prefill(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
    ) -> R<u32> {
        match self {
            Self::Mtp(r) => r.prefill(model, cache, tokens, chunk),
            Self::Dflash(r) => r.prefill(model, cache, tokens, chunk),
        }
    }

    /// [`DflashRounds::prefill_sampled`]; MTP rounds do not sample.
    pub fn prefill_sampled(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        params: &SampleParams,
    ) -> R<u32> {
        match self {
            Self::Mtp(_) => Err(Error::InvalidConfig("MTP rounds do not sample".into())),
            Self::Dflash(r) => r.prefill_sampled(model, cache, tokens, chunk, params),
        }
    }

    /// Whether these rounds can draft a request sampled with `params`.
    pub fn samples(&self, params: &SampleParams) -> bool {
        matches!(self, Self::Dflash(_)) && crate::spec_sample::drafting_supported(params)
    }

    /// See [`DflashRounds::set_penalties`].
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) -> bool {
        match self {
            Self::Mtp(_) => false,
            Self::Dflash(r) => r.set_penalties(presence, frequency),
        }
    }

    /// See [`DflashRounds::take_sampler`].
    pub fn take_sampler(&mut self) -> Option<HostSampler> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => r.take_sampler(),
        }
    }

    pub fn round(&mut self, model: &Model, cache: &mut Cache, next: u32) -> R<Vec<u32>> {
        match self {
            Self::Mtp(r) => r.round(model, cache, next),
            Self::Dflash(r) => r.round(model, cache, next),
        }
    }

    pub fn settle(&mut self, model: &Model, cache: &mut Cache, keep: usize) -> R<()> {
        match self {
            Self::Mtp(r) => r.settle(model, cache, keep),
            Self::Dflash(r) => r.settle(model, cache, keep),
        }
    }

    pub fn stop(&mut self) {
        match self {
            Self::Mtp(r) => r.stop(),
            Self::Dflash(r) => r.stop_all(),
        }
    }

    pub fn stats(&self) -> &PositionStats {
        match self {
            Self::Mtp(r) => r.stats(),
            Self::Dflash(r) => r.stats(),
        }
    }

    pub fn timing(&self) -> RoundTiming {
        match self {
            Self::Mtp(r) => r.timing(),
            Self::Dflash(r) => r.timing(),
        }
    }

    pub fn gamma(&self) -> usize {
        match self {
            Self::Mtp(r) => r.gamma(),
            Self::Dflash(r) => r.gamma(),
        }
    }

    pub fn reset_stats(&mut self) {
        match self {
            Self::Mtp(r) => r.reset_stats(),
            Self::Dflash(r) => r.reset_stats(),
        }
    }

    /// The round policy's counters, for a DFlash drafter.
    pub fn counters(&self) -> Option<&PolicyCounters> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => Some(r.counters()),
        }
    }

    /// The MTP head, for an MTP drafter.
    pub fn into_mtp(self) -> Option<Mtp> {
        match self {
            Self::Mtp(r) => Some(r.into_mtp()),
            Self::Dflash(_) => None,
        }
    }

    /// The DFlash draft, for a DFlash drafter.
    pub fn into_dflash(self) -> Option<Dflash> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => Some(r.into_draft()),
        }
    }
}

#[cfg(test)]
mod sampled_tests;
#[cfg(test)]
mod tests;
