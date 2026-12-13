//! MTP speculation with γ drafts per round, on every backend.
//!
//! A round starts when the caller passes `next`, the greedy token the
//! previous round (or the prefill) emitted. The head drafts γ tokens after it,
//! chaining its own output streams as the hidden state of the next draft; the
//! target verifies `[next, d0 .. d(γ-1)]` in one call; the longest prefix of
//! drafts equal to the target's greedy tokens is accepted and the target's
//! token after it is the bonus. The main cache keeps `next` and the accepted
//! drafts; the head's chained positions are dropped and the accepted rows are
//! fed to it with the target's own streams, which also yields the next round's
//! first draft.
//!
//! Verification is exact on both paths: the fused Metal [`Model::verify`]
//! gives every row the one-row decode step's bits (sequentially past two
//! rows), and the op path's [`Model::verify_rows`] runs one K-row forward with
//! the per-row pieces of `TACHYON_VERIFY_EXACT` and restores the recurrent
//! states by replay ([`Model::rollback`]). The emitted tokens are therefore
//! those of plain greedy decoding whenever the K-row forward matches the
//! one-row step (measured by `qwen4_spec_k`).

use std::time::{Duration, Instant};

use tachyon_core::Error;
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Cache, Model, Mtp, MtpCache, RowsVerified, Verified, argmax_rows};

use crate::spec::{CostModel, PositionStats, SpecBackend, choose_gamma, prefix_accept};

type R<T> = Result<T, Error>;

/// One round's verification, kept until the next round for a settle.
pub(crate) enum Block {
    /// `partial[i]` is the cache after positions `0..=i`.
    Fused(Verified),
    Rows(RowsVerified),
}

impl Block {
    /// Verify `ids` after `cache` on the fused kernels when the model has
    /// them, else on the op path.
    pub(crate) fn run(model: &Model, cache: &mut Cache, ids: &[u32]) -> R<Self> {
        Ok(if model.verify_supported() {
            Self::Fused(model.verify(cache, ids)?)
        } else {
            Self::Rows(model.verify_rows(cache, ids)?)
        })
    }

    pub(crate) fn logits(&self) -> &MlxArray {
        match self {
            Self::Fused(v) => &v.logits,
            Self::Rows(v) => &v.logits,
        }
    }

    pub(crate) fn hidden(&self) -> &MlxArray {
        match self {
            Self::Fused(v) => &v.hidden,
            Self::Rows(v) => &v.hidden,
        }
    }

    /// Shorten `cache`, which holds `held` of the block's positions, to `keep`.
    pub(crate) fn keep(&self, model: &Model, cache: &mut Cache, keep: usize, held: usize) -> R<()> {
        if keep == held {
            return Ok(());
        }
        match self {
            Self::Fused(v) => {
                let partial = v.partial.get(keep.wrapping_sub(1)).ok_or_else(|| {
                    Error::InvalidConfig(format!("no partial cache after {keep} positions"))
                })?;
                cache.rollback(partial.try_clone()?);
                Ok(())
            }
            Self::Rows(v) => model.rollback(cache, v, keep),
        }
    }
}

pub(crate) fn leading_rows(a: &MlxArray, n: usize) -> R<MlxArray> {
    let shape = a.shape();
    a.slice(
        &[0, 0, 0],
        &[shape[0] as i32, n as i32, shape[2] as i32],
        &[1, 1, 1],
    )
}

fn last_row(a: &MlxArray) -> R<MlxArray> {
    let shape = a.shape();
    let s = shape[1] as i32;
    a.slice(
        &[0, s - 1, 0],
        &[shape[0] as i32, s, shape[2] as i32],
        &[1, 1, 1],
    )
}

/// Wall time per phase, summed over rounds.
#[derive(Clone, Copy, Debug, Default)]
pub struct RoundTiming {
    /// Head steps that chain drafts (host reads included).
    pub draft: Duration,
    /// The verification up to the greedy tokens on the host.
    pub verify: Duration,
    /// Cache commit and the head's re-feed submission.
    pub commit: Duration,
}

/// The backend this process verifies on: Metal when MLX has it, else CUDA
/// when an NVIDIA driver is present.
pub fn detect_backend() -> SpecBackend {
    if tachyon_mlx::metal_available() {
        SpecBackend::Metal
    } else if std::path::Path::new("/proc/driver/nvidia/version").exists() {
        SpecBackend::Cuda
    } else {
        SpecBackend::Cpu
    }
}

/// The verification cost model of `backend` for adaptive depth, or
/// `TACHYON_SPEC_COST` (`m2,m3,...;draft`, see [`CostModel::parse`]).
///
/// Metal fused: m(2) = 0.96 measured (pair kernels), deeper rows sequential.
/// Elsewhere: Qwen4-35B-A3B as a bandwidth-bound MoE step. Of about 1.68 GB
/// read per token at 4.5 bits, routed experts are 0.57 GB, so 66% is shared
/// by all rows; a draft step reads one layer and the 0.29 GB head (0.19). An
/// estimate from the weight shapes: a launch-bound GPU step makes rows and
/// drafts cheaper, so replace it with the bench's measured line.
pub fn cost_model(backend: SpecBackend, fused: bool) -> CostModel {
    if let Some(cost) = std::env::var("TACHYON_SPEC_COST")
        .ok()
        .and_then(|v| CostModel::parse(&v))
    {
        return cost;
    }
    match (backend, fused) {
        (SpecBackend::Metal, true) => CostModel {
            verify: vec![1.0, 0.96, 3.0, 4.0, 5.0],
            draft: 0.12,
        },
        _ => CostModel::moe_bandwidth(0.66, 256, 8, 0.19, 9),
    }
}

/// γ-draft MTP rounds over a [`Model`] and its [`Cache`], which the caller
/// owns; this holds the head and its cache.
pub struct MtpRounds {
    mtp: Mtp,
    cache: MtpCache,
    gamma: usize,
    max_gamma: usize,
    adaptive: bool,
    cost: CostModel,
    stats: PositionStats,
    /// The head's logits `[1, 1, vocab]` and stream `[1, 1, hc * d]` for the
    /// position after `next`: the first draft of the next round.
    head: Option<(MlxArray, MlxArray)>,
    /// The last round's block and how many of its positions the cache holds.
    last: Option<(Block, usize)>,
    timing: RoundTiming,
}

impl MtpRounds {
    /// `gamma` drafts per round; with `adaptive`, the depth follows
    /// [`choose_gamma`] over `cost` between 1 and `max_gamma`.
    pub fn new(mtp: Mtp, gamma: usize, max_gamma: usize, adaptive: bool, cost: CostModel) -> Self {
        let cache = mtp.new_cache();
        let max_gamma = max_gamma.max(gamma).max(1);
        Self {
            mtp,
            cache,
            gamma: gamma.max(1),
            max_gamma,
            adaptive,
            cost,
            stats: PositionStats::new(if adaptive { 0.98 } else { 1.0 }),
            head: None,
            last: None,
            timing: RoundTiming::default(),
        }
    }

    pub fn into_mtp(self) -> Mtp {
        self.mtp
    }

    pub fn gamma(&self) -> usize {
        self.gamma
    }

    pub fn set_gamma(&mut self, gamma: usize) {
        self.gamma = gamma.max(1);
        self.max_gamma = self.max_gamma.max(self.gamma);
    }

    pub fn stats(&self) -> &PositionStats {
        &self.stats
    }

    pub fn timing(&self) -> RoundTiming {
        self.timing
    }

    pub fn reset_stats(&mut self) {
        self.stats = PositionStats::new(if self.adaptive { 0.98 } else { 1.0 });
        self.timing = RoundTiming::default();
    }

    /// Whether a round can start: a prefill ran and no settle since.
    pub fn ready(&self) -> bool {
        self.head.is_some()
    }

    /// Stop drafting without touching the main cache (a new prefill follows).
    pub fn stop(&mut self) {
        self.head = None;
        self.last = None;
    }

    /// Prefill `tokens` into a fresh `cache` in `chunk`-token pieces (the
    /// plain prefill's grid, so the rows keep its bits), the last token alone,
    /// and feed the head every position. Returns the first greedy token.
    pub fn prefill(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
    ) -> R<u32> {
        self.prefill_with(model, cache, tokens, chunk, || false)
    }

    /// [`Self::prefill`], polling `cancelled` between chunks: a cancelled
    /// prefill stops before the next chunk and leaves the rounds stopped (the
    /// head's state no longer matches any cache), so the caller drops the
    /// partial cache and the sequence record as it does for a cancelled plain
    /// prefill.
    pub fn prefill_with(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        cancelled: impl Fn() -> bool,
    ) -> R<u32> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        self.head = None;
        self.last = None;
        *cache = model.new_cache();
        let head_len = tokens.len() - 1;
        let mut hidden = Vec::new();
        let mut at = 0;
        while at < head_len {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let end = (at + chunk.max(1)).min(head_len);
            hidden.push(model.forward_cached_hidden(cache, &tokens[at..end])?.1);
            at = end;
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let (logits, h) = model.forward_cached_hidden(cache, &tokens[head_len..])?;
        hidden.push(h);
        let first = argmax_rows(&logits)?[0];
        let hidden = if hidden.len() == 1 {
            hidden.remove(0)
        } else {
            let refs: Vec<&MlxArray> = hidden.iter().collect();
            tachyon_mlx::concatenate(&refs, 1)?
        };
        self.cache = self.mtp.new_cache();
        let mut ids = tokens[1..].to_vec();
        ids.push(first);
        let (logits, streams) = self.mtp.forward(model, &mut self.cache, &hidden, &ids)?;
        let stream = last_row(&streams)?;
        tachyon_mlx::async_eval(&[&logits, &stream])?;
        self.head = Some((logits, stream));
        Ok(first)
    }

    /// One round after the caller passed `next`. Returns the emitted tokens
    /// (accepted drafts and the bonus, at least one); the cache then holds
    /// `next` and every emitted token but the last.
    pub fn round(&mut self, model: &Model, cache: &mut Cache, next: u32) -> R<Vec<u32>> {
        let (mut logits, mut stream) = self
            .head
            .take()
            .ok_or_else(|| Error::InvalidConfig("MTP round before prefill".into()))?;
        self.last = None;
        let t0 = Instant::now();
        let base = self.cache.len;
        let gamma = self.gamma;
        let mut drafts = Vec::with_capacity(gamma);
        for j in 0..gamma {
            let draft = argmax_rows(&logits)?[0];
            drafts.push(draft);
            if j + 1 < gamma {
                let (l, s) = self
                    .mtp
                    .forward(model, &mut self.cache, &stream, &[draft])?;
                logits = l;
                stream = s;
            }
        }
        let t1 = Instant::now();
        let mut ids = Vec::with_capacity(gamma + 1);
        ids.push(next);
        ids.extend_from_slice(&drafts);
        let block = Block::run(model, cache, &ids)?;
        let greedy = argmax_rows(block.logits())?;
        let t2 = Instant::now();
        let accepted = prefix_accept(&drafts, &greedy[..gamma]);
        let keep = accepted + 1;
        block.keep(model, cache, keep, gamma + 1)?;
        self.cache.truncate(base)?;
        let hidden = leading_rows(block.hidden(), keep)?;
        let (logits, streams) =
            self.mtp
                .forward(model, &mut self.cache, &hidden, &greedy[..keep])?;
        let stream = last_row(&streams)?;
        tachyon_mlx::async_eval(&[&logits, &stream])?;
        self.head = Some((logits, stream));
        self.last = Some((block, keep));
        self.stats.record(gamma, accepted);
        self.timing.draft += t1 - t0;
        self.timing.verify += t2 - t1;
        self.timing.commit += t2.elapsed();
        if self.adaptive && self.stats.rounds().is_multiple_of(8) {
            self.gamma = choose_gamma(&self.stats, &self.cost, self.max_gamma, 0.8, 4.0).0;
        }
        Ok(greedy[..keep].to_vec())
    }

    /// Shorten the main cache to the first `keep` positions of the last
    /// round (`keep >= 1`: `next` is always kept) and stop drafting until the
    /// next [`Self::prefill`]; the head's state no longer matches the text.
    pub fn settle(&mut self, model: &Model, cache: &mut Cache, keep: usize) -> R<()> {
        self.head = None;
        if let Some((block, held)) = self.last.take() {
            block.keep(model, cache, keep.min(held), held)?;
        }
        Ok(())
    }
}
