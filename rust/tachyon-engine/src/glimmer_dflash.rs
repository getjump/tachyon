//! Speculative rounds for Muse Glimmer: the DFlash 2 draft and the copy
//! lookup over the generic round logic of [`crate::dflash_rounds`].
//!
//! The target is any [`GlimmerModel`] with its [`GlimmerCache`] (the MLX model,
//! or a fake in tests). A round verifies `[next, proposals]`, keeps the accepted prefix
//! by truncating the cache to it, and hands the captured rows of the kept
//! positions to the draft's context.
//!
//! Exactness: with `TACHYON_VERIFY_EXACT` on (the default) every verified row
//! is a one-row forward, so its bits are a decode step's and greedy output is
//! identical to plain decoding; rows after the first mismatch are not run.
//! With `TACHYON_VERIFY_EXACT=0` the rows go through one multi-row forward,
//! which may round differently. The call that runs rows is [`Verifier`], so a
//! cheaper row-invariant multi-row forward can replace it.
//!
//! The draft reads the target's raw token-table rows (no embedding norm) and
//! raw head logits (no scale, no softcap), and the residual stream entering
//! layer `target_layer_ids[i] + 1`, as llama.cpp and SGLang feed it.

use tachyon_core::Error;
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Dflash, DflashCache, Proposal};

use crate::dflash_rounds::{
    DraftSampling, PolicyConfig, PolicyCounters, RoundDraft, RoundPolicy, RoundTarget,
    run_round_with, run_sampled_round,
};
use crate::mtp_rounds::{RoundTiming, leading_rows};
use crate::sample::SampleParams;
use crate::spec::PositionStats;
use crate::spec_sample::{
    DraftDist, HostSampler, Rng, RowPenalty, TopK, Verify, device_topk, dist_from_topk,
};

type R<T> = Result<T, Error>;

/// Marks a row of a verification that was not run (after the first mismatch
/// in exact mode); never equal to a proposal.
const NOT_RUN: u32 = u32::MAX;

/// The model side of a Glimmer target: no state besides weights.
pub trait GlimmerModel {
    type Cache: GlimmerCache;

    fn new_cache(&self) -> Self::Cache;
    /// Final-normed hidden rows `[1, n, d]` of `ids` appended to `cache`, and
    /// with `capture` the residual entering each listed layer, concatenated
    /// on the last axis `[1, n, capture.len() * d]`.
    fn forward(
        &self,
        ids: &[u32],
        cache: &mut Self::Cache,
        capture: &[usize],
    ) -> R<(MlxArray, Option<MlxArray>)>;
    /// Logits `[1, n, vocab]` of hidden rows, scaled and softcapped.
    fn head(&self, h: &MlxArray) -> R<MlxArray>;
    /// Vocabulary size; proposals outside it are dropped.
    fn vocab(&self) -> usize;
    /// Raw token-table rows `[1, n, d]`, for the draft's input.
    fn embed(&self, ids: &[u32]) -> R<MlxArray>;
    /// Logits of hidden rows as the draft's selector reads them.
    fn draft_head(&self, h: &MlxArray) -> R<MlxArray>;
}

/// The KV state of a Glimmer target.
pub trait GlimmerCache {
    /// Positions held.
    fn positions(&self) -> usize;
    /// Drop positions past `len`; exact for up to a verification's rows,
    /// also after the sliding window has wrapped.
    fn truncate(&mut self, len: usize) -> R<()>;
}

impl GlimmerModel for tachyon_model::muse_glimmer::model::Model {
    type Cache = tachyon_model::muse_glimmer::cache::Cache;

    fn new_cache(&self) -> Self::Cache {
        Self::new_cache(self)
    }

    fn forward(
        &self,
        ids: &[u32],
        cache: &mut Self::Cache,
        capture: &[usize],
    ) -> R<(MlxArray, Option<MlxArray>)> {
        Self::forward(self, ids, cache, capture)
    }

    fn head(&self, h: &MlxArray) -> R<MlxArray> {
        Self::head(self, h)
    }

    fn vocab(&self) -> usize {
        self.config().vocab
    }

    fn embed(&self, ids: &[u32]) -> R<MlxArray> {
        Self::embed(self, ids)
    }

    /// The draft's selector scores add the head's logits to its codebook
    /// terms; llama.cpp and SGLang give it the head product without the
    /// scale and softcap (the draft's config names neither).
    fn draft_head(&self, h: &MlxArray) -> R<MlxArray> {
        self.head_raw(h)
    }
}

impl GlimmerCache for tachyon_model::muse_glimmer::cache::Cache {
    fn positions(&self) -> usize {
        Self::len(self)
    }

    fn truncate(&mut self, len: usize) -> R<()> {
        Self::truncate(self, len)
    }
}

/// How verification rows run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verifier {
    /// One forward per row, stopping after the first row whose token is not
    /// the next proposal: every row has a decode step's bits.
    Exact,
    /// All rows in one forward.
    Batched,
}

impl Verifier {
    /// `TACHYON_VERIFY_EXACT`: `0` is [`Self::Batched`], anything else (and
    /// unset) [`Self::Exact`].
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        match get("TACHYON_VERIFY_EXACT").as_deref().map(str::trim) {
            Some("0") => Self::Batched,
            _ => Self::Exact,
        }
    }

    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }
}

/// Greedy token per row of `logits` `[1, n, vocab]`.
fn argmax_rows(logits: &MlxArray) -> R<Vec<u32>> {
    tachyon_model::qwen4::argmax_rows(logits)
}

fn concat_rows(parts: &[MlxArray], axis: i32) -> R<MlxArray> {
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    let refs: Vec<&MlxArray> = parts.iter().collect();
    tachyon_mlx::concatenate(&refs, axis)
}

/// The rows a verification produced.
struct Rows {
    logits: MlxArray,
    aux: Option<MlxArray>,
    /// Rows run (all of them unless an exact verification stopped early).
    run: usize,
}

fn run_rows<M: GlimmerModel>(
    m: &M,
    cache: &mut M::Cache,
    mode: Verifier,
    ids: &[u32],
    capture: &[usize],
    stop_at_mismatch: bool,
) -> R<Rows> {
    match mode {
        Verifier::Batched => {
            let (h, aux) = m.forward(ids, cache, capture)?;
            Ok(Rows {
                logits: m.head(&h)?,
                aux,
                run: ids.len(),
            })
        }
        Verifier::Exact => {
            let mut logits = Vec::with_capacity(ids.len());
            let mut aux = Vec::new();
            for i in 0..ids.len() {
                let (h, a) = m.forward(&ids[i..=i], cache, capture)?;
                let l = m.head(&h)?;
                let stop =
                    stop_at_mismatch && i + 1 < ids.len() && argmax_rows(&l)?[0] != ids[i + 1];
                logits.push(l);
                aux.extend(a);
                if stop {
                    break;
                }
            }
            Ok(Rows {
                run: logits.len(),
                logits: concat_rows(&logits, 1)?,
                aux: if aux.is_empty() {
                    None
                } else {
                    Some(concat_rows(&aux, 1)?)
                },
            })
        }
    }
}

/// A [`GlimmerModel`] with its cache as a [`RoundTarget`].
pub struct GlimmerTarget<'a, M: GlimmerModel> {
    model: &'a M,
    cache: &'a mut M::Cache,
    capture: &'a [usize],
    mode: Verifier,
    /// The cache length before the last verification, and the rows it holds.
    last: &'a mut Option<(usize, usize)>,
}

impl<M: GlimmerModel> RoundTarget for GlimmerTarget<'_, M> {
    type Aux = Option<MlxArray>;

    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)> {
        let base = self.cache.positions();
        *self.last = None;
        let rows = run_rows(self.model, self.cache, self.mode, ids, self.capture, true)?;
        let mut greedy = argmax_rows(&rows.logits)?;
        greedy.resize(ids.len(), NOT_RUN);
        *self.last = Some((base, rows.run));
        Ok((greedy, rows.aux))
    }

    fn keep(&mut self, keep: usize) -> R<()> {
        if let Some((base, held)) = self.last
            && keep < *held
        {
            self.cache.truncate(*base + keep)?;
            *held = keep;
        }
        Ok(())
    }

    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux> {
        aux.as_ref().map(|a| leading_rows(a, keep)).transpose()
    }

    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        *self.last = None;
        let (h, aux) = self.model.forward(&[token], self.cache, self.capture)?;
        let token = argmax_rows(&self.model.head(&h)?)?[0];
        Ok((token, aux))
    }

    fn verify_topk(
        &mut self,
        ids: &[u32],
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Self::Aux)> {
        let base = self.cache.positions();
        *self.last = None;
        let rows = run_rows(self.model, self.cache, self.mode, ids, self.capture, false)?;
        let top = device_topk(&rows.logits, p, penalty)?;
        *self.last = Some((base, rows.run));
        Ok((top, rows.aux))
    }
}

/// Proposals from the draft and the target's embedding and head.
struct LmDraft<'a, M: GlimmerModel> {
    draft: &'a Dflash,
    model: &'a M,
    cache: &'a mut DflashCache,
    pending: &'a mut Vec<MlxArray>,
    pending_rows: &'a mut usize,
    confidence: &'a mut Vec<f32>,
    sampling: DraftSampling,
}

impl<M: GlimmerModel> LmDraft<'_, M> {
    fn flush(&mut self) -> R<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let rows: Vec<&MlxArray> = self.pending.iter().collect();
        let all = tachyon_mlx::concatenate(&rows, 1)?;
        self.pending.clear();
        *self.pending_rows = 0;
        self.draft.append_context(self.cache, &all)
    }

    fn proposal(&mut self, anchor: u32) -> R<Proposal> {
        self.flush()?;
        self.draft.propose_with(
            &|ids| self.model.embed(ids),
            &|h| self.model.draft_head(h),
            self.cache,
            anchor,
        )
    }
}

impl<M: GlimmerModel> RoundDraft<Option<MlxArray>> for LmDraft<'_, M> {
    fn context_len(&self) -> usize {
        self.cache.len + *self.pending_rows
    }

    fn propose(&mut self, anchor: u32) -> R<Vec<u32>> {
        let proposal = self.proposal(anchor)?;
        *self.confidence = proposal.confidence;
        let mut tokens = proposal.tokens;
        // A draft with non-finite scores can name an id past the vocabulary.
        if let Some(bad) = tokens
            .iter()
            .position(|&t| t as usize >= self.model.vocab())
        {
            tokens.truncate(bad);
        }
        Ok(tokens)
    }

    fn append(&mut self, aux: &Option<MlxArray>) -> R<()> {
        self.flush()?;
        match aux {
            Some(a) => self.draft.append_context(self.cache, a),
            None => Ok(()),
        }
    }

    fn confidence(&self) -> &[f32] {
        self.confidence
    }

    fn defer(&mut self, aux: &Option<MlxArray>) -> R<()> {
        if let Some(a) = aux {
            *self.pending_rows += a.shape()[1];
            self.pending.push(a.clone());
        }
        Ok(())
    }

    fn propose_sampled(
        &mut self,
        anchor: u32,
        temperature: f32,
        rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        let proposal = self.proposal(anchor)?;
        let (mut tokens, mut q, mut confidence) = self.sampling.draw(&proposal, temperature, rng);
        if let Some(bad) = tokens
            .iter()
            .position(|&t| t as usize >= self.model.vocab())
        {
            tokens.truncate(bad);
            q.truncate(bad);
            confidence.truncate(bad);
        }
        *self.confidence = confidence;
        Ok((tokens, q))
    }
}

/// No draft: the copy lookup alone proposes.
struct NoDraft;

impl RoundDraft<Option<MlxArray>> for NoDraft {
    fn context_len(&self) -> usize {
        0
    }

    fn propose(&mut self, _anchor: u32) -> R<Vec<u32>> {
        Ok(Vec::new())
    }

    fn append(&mut self, _aux: &Option<MlxArray>) -> R<()> {
        Ok(())
    }
}

/// Rounds over a Glimmer target: with a draft, DFlash 2 (and the copy
/// lookup if `TACHYON_DFLASH_COPY` is set); without one, the copy lookup
/// alone (a round that finds no copy is a plain step).
pub struct GlimmerRounds {
    draft: Option<Dflash>,
    cache: Option<DflashCache>,
    capture: Vec<usize>,
    policy: RoundPolicy,
    mode: Verifier,
    ready: bool,
    stats: PositionStats,
    last: Option<(usize, usize)>,
    timing: RoundTiming,
    pending: Vec<MlxArray>,
    pending_rows: usize,
    confidence: Vec<f32>,
    sampler: Option<HostSampler>,
    sampling: DraftSampling,
    verify: Verify,
}

impl GlimmerRounds {
    /// Rounds as the environment selects them: the policy
    /// ([`PolicyConfig::from_env`]) and the verifier ([`Verifier::from_env`]).
    /// Without a draft the copy lookup must be set, or this is `None`.
    pub fn from_env(draft: Option<Dflash>) -> Option<Self> {
        let block = draft.as_ref().map_or(16, |d| d.cfg.block);
        let mut cfg = PolicyConfig::from_env(crate::dflash_rounds::dflash_width(block));
        if draft.is_none() {
            cfg.copy.as_ref()?;
            cfg.giveup = None;
            cfg.conf_cum = None;
        }
        Some(Self::with_policy(draft, cfg, Verifier::from_env()))
    }

    pub fn with_policy(draft: Option<Dflash>, cfg: PolicyConfig, mode: Verifier) -> Self {
        let mut cfg = cfg;
        let block = draft.as_ref().map_or(16, |d| d.cfg.block);
        cfg.width = cfg.width.clamp(2, block.max(2));
        let capture = draft
            .as_ref()
            .map_or_else(Vec::new, |d| d.cfg.capture_layers());
        let cache = draft.as_ref().map(|d| d.new_cache());
        Self {
            draft,
            cache,
            capture,
            policy: RoundPolicy::new(cfg),
            mode,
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

    pub fn set_draft_sampling(&mut self, sampling: DraftSampling) {
        self.sampling = sampling;
    }

    pub fn set_verify(&mut self, verify: Verify) {
        self.verify = verify;
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    pub fn mode(&self) -> Verifier {
        self.mode
    }

    pub fn sampling(&self) -> bool {
        self.sampler.is_some()
    }

    pub fn set_penalties(&mut self, presence: f32, frequency: f32) -> bool {
        match &mut self.sampler {
            Some(s) => {
                s.set_penalties(presence, frequency);
                true
            }
            None => false,
        }
    }

    pub fn take_sampler(&mut self) -> Option<HostSampler> {
        self.sampler.take()
    }

    pub fn counters(&self) -> &PolicyCounters {
        self.policy.counters()
    }

    /// The draft's context arrays, for a graph-boundary `eval`.
    pub fn context_arrays(&self) -> Vec<MlxArray> {
        self.cache
            .as_ref()
            .map(|c| c.arrays().into_iter().cloned().collect())
            .unwrap_or_default()
    }

    /// The draft, when there is one.
    pub fn into_draft(self) -> Option<Dflash> {
        self.draft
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
        self.sampler = None;
    }

    /// Begin a prefill of `tokens` whose cache already holds the first `at`
    /// of them (a reused prefix, or 0). The draft's context starts empty at
    /// `at`: its first rounds read only the positions prefilled from here,
    /// which costs acceptance, never output.
    pub fn start_prefill(&mut self, tokens: &[u32], at: usize) {
        self.stop();
        self.cache = self.draft.as_ref().map(|d| d.new_cache_at(at));
        self.pending.clear();
        self.pending_rows = 0;
        self.policy.reset(tokens);
    }

    /// One prefill piece: `tokens` through the target with the draft's
    /// layers captured and appended to its context. With `last`, returns the
    /// piece's last-row logits `[1, 1, vocab]`.
    pub fn prefill_piece<M: GlimmerModel>(
        &mut self,
        model: &M,
        cache: &mut M::Cache,
        tokens: &[u32],
        last: bool,
    ) -> R<Option<MlxArray>> {
        let (h, aux) = model.forward(tokens, cache, &self.capture)?;
        self.take_context(aux.as_ref())?;
        if !last {
            return Ok(None);
        }
        let n = h.shape()[1] as i32;
        let d = h.shape()[2] as i32;
        let row = h.slice(&[0, n - 1, 0], &[1, n, d], &[1, 1, 1])?;
        model.head(&row).map(Some)
    }

    /// End a prefill with the last prompt row's `logits`: the first token
    /// (greedy, or drawn with `params`, after which the rounds sample until
    /// the next prefill); arms the rounds.
    pub fn finish_prefill(&mut self, logits: &MlxArray, params: Option<&SampleParams>) -> R<u32> {
        let first = match params {
            None => {
                self.sampler = None;
                argmax_rows(logits)?[0]
            }
            Some(params) => {
                let mut sampler = HostSampler::new(*params)?;
                let top = device_topk(logits, sampler.params(), None)?.swap_remove(0);
                let first = dist_from_topk(&top, sampler.params()).sample(sampler.rng().uniform());
                sampler.record(&[first]);
                self.sampler = Some(sampler);
                first
            }
        };
        self.ready = true;
        Ok(first)
    }

    /// Prefill `tokens` into a fresh cache in `chunk`-token pieces, the last
    /// piece ending at the last token (the plain graph's grid). Returns the
    /// first token.
    pub fn prefill<M: GlimmerModel>(
        &mut self,
        model: &M,
        cache: &mut M::Cache,
        tokens: &[u32],
        chunk: usize,
        params: Option<&SampleParams>,
    ) -> R<u32> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        *cache = model.new_cache();
        self.start_prefill(tokens, 0);
        let pieces = tokens.chunks(chunk.max(1)).count();
        let mut logits = None;
        for (i, piece) in tokens.chunks(chunk.max(1)).enumerate() {
            logits = self.prefill_piece(model, cache, piece, i + 1 == pieces)?;
        }
        let logits = logits.expect("a prompt has a last piece");
        self.finish_prefill(&logits, params)
    }

    fn take_context(&mut self, aux: Option<&MlxArray>) -> R<()> {
        if let (Some(draft), Some(cache), Some(aux)) = (&self.draft, &mut self.cache, aux) {
            draft.append_context(cache, aux)?;
        }
        Ok(())
    }

    /// One round after the caller passed `next`: the emitted tokens (at
    /// least one); the target then holds `next` and every emitted token but
    /// the last.
    pub fn round<M: GlimmerModel>(
        &mut self,
        model: &M,
        cache: &mut M::Cache,
        next: u32,
    ) -> R<Vec<u32>> {
        if !self.ready {
            return Err(Error::InvalidConfig("Glimmer round before prefill".into()));
        }
        if let Some(c) = &self.cache
            && c.len + self.pending_rows != cache.positions()
        {
            return Err(Error::InvalidConfig(format!(
                "draft context covers {} positions, the cache {}",
                c.len + self.pending_rows,
                cache.positions()
            )));
        }
        let mut target = GlimmerTarget {
            model,
            cache,
            capture: &self.capture,
            mode: self.mode,
            last: &mut self.last,
        };
        if let (Some(draft), Some(dcache)) = (&self.draft, &mut self.cache) {
            let mut d = LmDraft {
                draft,
                model,
                cache: dcache,
                pending: &mut self.pending,
                pending_rows: &mut self.pending_rows,
                confidence: &mut self.confidence,
                sampling: self.sampling,
            };
            return match &mut self.sampler {
                Some(sampler) => run_sampled_round(
                    &mut self.policy,
                    &mut target,
                    &mut d,
                    sampler,
                    self.verify,
                    next,
                    &mut self.stats,
                    &mut self.timing,
                ),
                None => run_round_with(
                    &mut self.policy,
                    &mut target,
                    &mut d,
                    next,
                    &mut self.stats,
                    &mut self.timing,
                ),
            };
        }
        match &mut self.sampler {
            Some(sampler) => run_sampled_round(
                &mut self.policy,
                &mut target,
                &mut NoDraft,
                sampler,
                self.verify,
                next,
                &mut self.stats,
                &mut self.timing,
            ),
            None => run_round_with(
                &mut self.policy,
                &mut target,
                &mut NoDraft,
                next,
                &mut self.stats,
                &mut self.timing,
            ),
        }
    }

    /// Shorten the cache to the first `keep` positions of the last round and
    /// stop drafting until the next prefill.
    pub fn settle(&mut self, cache: &mut impl GlimmerCache, keep: usize) -> R<()> {
        self.ready = false;
        if let Some((base, held)) = self.last.take()
            && keep < held
        {
            cache.truncate(base + keep)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
