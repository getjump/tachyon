//! Observability of the prefix cache: why a prefill reused what it reused.
//!
//! [`PrefixReport`] is what the last prefill of a [`crate::decode::ModelGraph`]
//! found in the snapshot store; `tachyon-serve` prints one line per request
//! from it ([`PrefixReport::log_line`]). The classification itself
//! ([`classify`]) is pure, so the miss reasons are unit tested without a model.

use std::collections::VecDeque;

use crate::prefill::ChunkPlan;

/// Why a prefill did not reuse the longest prefix it could have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissReason {
    /// Everything reusable was reused (a hit with nothing longer lost, or a
    /// cold prefix nothing was ever stored for: see `NoCandidate`).
    None,
    /// No stored snapshot is a token prefix of the prompt (and none was
    /// evicted that would have been).
    NoCandidate,
    /// A snapshot that would have continued was dropped by the slot or token
    /// budget before this request came.
    Evicted,
    /// A stored snapshot is a token prefix on a plan boundary but was computed
    /// under other split points, or under another snapshot-key state: its rows are not the ones a cold run gives.
    KeyMismatch,
    /// A stored snapshot is a token prefix but not on a boundary of this
    /// prompt's chunk plan.
    OffGrid,
    /// The prefix cache is off, or the prompt has nothing to reuse (one token).
    Disabled,
    /// A candidate exists, nothing explains why it was not used.
    Other,
}

impl MissReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NoCandidate => "no-candidate",
            Self::Evicted => "evicted",
            Self::KeyMismatch => "key-mismatch",
            Self::OffGrid => "off-grid",
            Self::Disabled => "disabled",
            Self::Other => "other",
        }
    }
}

/// What kind of snapshot served the prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitKind {
    /// Cold: nothing reused.
    None,
    /// The system-prefix snapshot (first split point).
    Anchor,
    /// A session's last-split / tail-grid snapshot (where the next turn goes).
    Tip,
    /// A sparse `TACHYON_PREFIX_EVERY` crossing.
    Crossing,
    /// Restored from the SSD store.
    Disk,
    /// The live cache of the previous request, which the prompt extends
    /// (`TACHYON_PREFIX_LIVE`).
    Live,
}

impl HitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Anchor => "anchor",
            Self::Tip => "tip",
            Self::Crossing => "crossing",
            Self::Disk => "disk",
            Self::Live => "live",
        }
    }
}

/// Role of a stored snapshot; decides how long it is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapKind {
    Anchor,
    Tip,
    Crossing,
}

impl SnapKind {
    /// The role of a snapshot taken at `end` of `plan`.
    pub fn at(plan: &ChunkPlan, end: usize) -> Self {
        if end == plan.first_split() {
            Self::Anchor
        } else if end == plan.last_split() || end == plan.tail_grid() {
            Self::Tip
        } else {
            Self::Crossing
        }
    }

    pub fn hit_kind(self) -> HitKind {
        match self {
            Self::Anchor => HitKind::Anchor,
            Self::Tip => HitKind::Tip,
            Self::Crossing => HitKind::Crossing,
        }
    }
}

/// Why a snapshot left the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Slot count or token budget.
    Budget,
    /// Dropped by an explicit clear or reuse was switched off.
    Cleared,
}

/// A dropped snapshot, remembered by length and a hash of its tokens so a later
/// prompt can be told "this would have continued from it".
#[derive(Clone, Debug)]
pub struct Tomb {
    pub len: usize,
    pub hash: u64,
    pub splits: Vec<usize>,
    pub cause: Cause,
}

pub const TOMB_SLOTS: usize = 32;

/// Bounded ring of [`Tomb`]s, oldest first.
#[derive(Debug, Default)]
pub struct Tombs(VecDeque<Tomb>);

impl Tombs {
    pub fn push(&mut self, tokens: &[u32], splits: &[usize], cause: Cause) {
        let tomb = Tomb {
            len: tokens.len(),
            hash: hash_tokens(tokens),
            splits: splits.to_vec(),
            cause,
        };
        // The same snapshot dropped twice (re-created then evicted again):
        // keep the newest record only.
        self.0
            .retain(|t| !(t.len == tomb.len && t.hash == tomb.hash && t.splits == tomb.splits));
        if self.0.len() == TOMB_SLOTS {
            self.0.pop_front();
        }
        self.0.push_back(tomb);
    }

    /// A snapshot back in the store is no longer lost.
    pub fn forget(&mut self, tokens: &[u32], splits: &[usize]) {
        let hash = hash_tokens(tokens);
        self.0
            .retain(|t| !(t.len == tokens.len() && t.hash == hash && t.splits == splits));
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = &Tomb> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// FNV-1a over the token ids.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// One stored snapshot as the classification sees it.
#[derive(Clone, Copy, Debug)]
pub struct Cand<'a> {
    pub tokens: &'a [u32],
    pub splits: &'a [usize],
    pub chunk: usize,
}

/// The store's answer for one prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub reason: MissReason,
    /// Tokens of the longest reusable prefix that was not used (0 for none).
    pub lost: usize,
    /// Stored snapshots that are strict token prefixes of the prompt.
    pub candidates: usize,
}

/// Classify a prefill of `tokens` under `plan` that reused `hit` tokens
/// (0 = cold) from the store `snaps`, with `tombs` the recently dropped.
///
/// The longest prefix that was available in principle and not used decides:
/// a live token-prefix snapshot the plan cannot continue (`OffGrid`: not on a
/// boundary; `KeyMismatch`: other split points below it) or a dropped one the
/// plan would have continued (`Evicted`, or `KeyMismatch` when the weights
/// changed). With nothing lost the answer is `None` for a hit, `NoCandidate`
/// for a cold prompt no stored snapshot shares a prefix with.
pub fn classify(
    enabled: bool,
    snaps: &[Cand<'_>],
    tombs: &Tombs,
    tokens: &[u32],
    plan: &ChunkPlan,
    hit: usize,
) -> Verdict {
    if !enabled || tokens.len() < 2 {
        return Verdict {
            reason: MissReason::Disabled,
            lost: 0,
            candidates: 0,
        };
    }
    let mut candidates = 0;
    let mut lost: Option<(usize, MissReason)> = None;
    let mut note = |len: usize, reason: MissReason| {
        if len > hit && lost.is_none_or(|(l, _)| len > l) {
            lost = Some((len, reason));
        }
    };
    for s in snaps {
        let len = s.tokens.len();
        if len == 0 || len >= tokens.len() || !tokens.starts_with(s.tokens) {
            continue;
        }
        candidates += 1;
        if !plan.is_boundary(len) {
            note(len, MissReason::OffGrid);
        } else if plan.splits_below(len) != s.splits || s.chunk != plan.chunk() {
            note(len, MissReason::KeyMismatch);
        }
    }
    for t in tombs.iter() {
        if t.len >= tokens.len() || t.len <= hit {
            continue;
        }
        // Tombstones record no chunk (diagnostics only): judged against
        // this plan's chunk, a tomb from another chunk size is not noted.
        if hash_tokens(&tokens[..t.len]) != t.hash
            || !plan.continues(t.len, &t.splits, plan.chunk())
        {
            continue;
        }
        let reason = match t.cause {
            Cause::Budget => MissReason::Evicted,
            Cause::Cleared => MissReason::KeyMismatch,
        };
        note(t.len, reason);
    }
    let (reason, lost) = match lost {
        Some((len, reason)) => (reason, len),
        None if hit > 0 => (MissReason::None, 0),
        None if candidates == 0 => (MissReason::NoCandidate, 0),
        None => (MissReason::Other, 0),
    };
    Verdict {
        reason,
        lost,
        candidates,
    }
}

/// What the last prefill found in the snapshot store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixReport {
    pub prompt_tokens: usize,
    /// Tokens reused (the snapshot's length), 0 when cold.
    pub hit_tokens: usize,
    pub hit_kind: HitKind,
    pub verdict: Verdict,
    /// Snapshots in the RAM store and the tokens they hold, before the
    /// prefill stored its own.
    pub store_snapshots: usize,
    pub store_tokens: usize,
}

impl PrefixReport {
    /// A prefill that never consults the store (speculative paths).
    pub fn disabled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            hit_tokens: 0,
            hit_kind: HitKind::None,
            verdict: Verdict {
                reason: MissReason::Disabled,
                lost: 0,
                candidates: 0,
            },
            store_snapshots: 0,
            store_tokens: 0,
        }
    }

    /// The one-line, `key=value` record `tachyon-serve` prints per request.
    ///
    /// `prefill_ms` is the time to the first token; `decode_ms_per_tok` is
    /// over the tokens after the first.
    pub fn log_line(
        &self,
        prefill_ms: f64,
        decode_ms_per_tok: f64,
        output_tokens: u32,
        finish: &str,
    ) -> String {
        format!(
            "tachyon: prefix prompt={} cached={} hit_kind={} candidates={} store={}/{} \
             miss={} lost={} prefill_ms={:.0} decode_ms_tok={:.1} out={} finish={}",
            self.prompt_tokens,
            self.hit_tokens,
            self.hit_kind.as_str(),
            self.verdict.candidates,
            self.store_snapshots,
            self.store_tokens,
            self.verdict.reason.as_str(),
            self.verdict.lost,
            prefill_ms,
            decode_ms_per_tok,
            output_tokens,
            finish,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<u32> {
        (0..n as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) >> 8)
            .collect()
    }

    fn cand<'a>(t: &'a [u32], s: &'a [usize]) -> Cand<'a> {
        Cand {
            tokens: t,
            splits: s,
            chunk: 4,
        }
    }

    // Chunk 4, splits at 8 and 20, head 24: boundaries 4,8,12,16,20,24.
    fn plan() -> ChunkPlan {
        ChunkPlan::new(24, 4, &[8, 20])
    }

    fn verdict(
        snaps: &[Cand],
        tombs: &Tombs,
        tokens: &[u32],
        hit: usize,
    ) -> (MissReason, usize, usize) {
        let v = classify(true, snaps, tombs, tokens, &plan(), hit);
        (v.reason, v.lost, v.candidates)
    }

    #[test]
    fn a_full_hit_is_none() {
        let t = ids(26);
        let s = [cand(&t[..20], &[8])];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 20),
            (MissReason::None, 0, 1)
        );
    }

    #[test]
    fn a_snapshot_from_another_chunk_is_a_key_mismatch() {
        let t = ids(26);
        let s = [Cand {
            tokens: &t[..20],
            splits: &[8],
            chunk: 8,
        }];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 0),
            (MissReason::KeyMismatch, 20, 1),
            "on the 4-grid at a split boundary, but computed in 8-chunks"
        );
    }

    #[test]
    fn nothing_stored_is_no_candidate() {
        let t = ids(26);
        assert_eq!(
            verdict(&[], &Tombs::default(), &t, 0),
            (MissReason::NoCandidate, 0, 0)
        );
        // A snapshot of another conversation shares no prefix.
        let other: Vec<u32> = (500..520).collect();
        let s = [cand(&other, &[8])];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 0),
            (MissReason::NoCandidate, 0, 0)
        );
    }

    #[test]
    fn disabled_and_one_token_prompts() {
        let t = ids(26);
        let v = classify(false, &[], &Tombs::default(), &t, &plan(), 0);
        assert_eq!(v.reason, MissReason::Disabled);
        let v = classify(true, &[], &Tombs::default(), &t[..1], &plan(), 0);
        assert_eq!(v.reason, MissReason::Disabled);
    }

    #[test]
    fn a_prefix_off_the_chunk_grid_is_off_grid() {
        let t = ids(26);
        // 10 is not a boundary of this plan (segment from 8: 12, 16, 20).
        let s = [cand(&t[..10], &[8])];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 0),
            (MissReason::OffGrid, 10, 1)
        );
    }

    #[test]
    fn a_prefix_under_other_split_points_is_a_key_mismatch() {
        let t = ids(26);
        // 16 is a boundary, but this plan has the split 8 below it.
        let s = [cand(&t[..16], &[])];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 0),
            (MissReason::KeyMismatch, 16, 1)
        );
    }

    #[test]
    fn a_dropped_snapshot_the_plan_would_continue_from_is_evicted() {
        let t = ids(26);
        let mut tombs = Tombs::default();
        tombs.push(&t[..20], &[8], Cause::Budget);
        // The anchor at 8 served the prompt; 20 was lost.
        let s = [cand(&t[..8], &[])];
        assert_eq!(verdict(&s, &tombs, &t, 8), (MissReason::Evicted, 20, 1));
        // A tomb of another conversation, or one the plan cannot continue,
        // says nothing.
        let other: Vec<u32> = (500..520).collect();
        let mut tombs = Tombs::default();
        tombs.push(&other, &[8], Cause::Budget);
        tombs.push(&t[..20], &[9], Cause::Budget);
        assert_eq!(verdict(&s, &tombs, &t, 8), (MissReason::None, 0, 1));
        // A tomb no longer than the hit is not a loss.
        let mut tombs = Tombs::default();
        tombs.push(&t[..8], &[], Cause::Budget);
        assert_eq!(verdict(&s, &tombs, &t, 8), (MissReason::None, 0, 1));
    }

    #[test]
    fn a_cleared_snapshot_is_a_key_mismatch_and_the_longest_loss_wins() {
        let t = ids(26);
        let mut tombs = Tombs::default();
        tombs.push(&t[..12], &[8], Cause::Budget);
        tombs.push(&t[..20], &[8], Cause::Cleared);
        assert_eq!(
            verdict(&[], &tombs, &t, 0),
            (MissReason::KeyMismatch, 20, 0)
        );
        // A re-created snapshot is not lost any more.
        tombs.forget(&t[..20], &[8]);
        assert_eq!(verdict(&[], &tombs, &t, 0), (MissReason::Evicted, 12, 0));
    }

    #[test]
    fn a_candidate_nothing_explains_is_other() {
        let t = ids(26);
        // Usable on paper (boundary, same splits) yet no hit was reported.
        let s = [cand(&t[..20], &[8])];
        assert_eq!(
            verdict(&s, &Tombs::default(), &t, 0),
            (MissReason::Other, 0, 1)
        );
    }

    #[test]
    fn tombs_are_bounded_and_deduplicated() {
        let mut tombs = Tombs::default();
        let t = ids(64);
        for n in 1..=(TOMB_SLOTS + 10) {
            tombs.push(&t[..n.min(63)], &[], Cause::Budget);
        }
        assert_eq!(tombs.len(), TOMB_SLOTS);
        let before = tombs.len();
        tombs.push(&t[..63], &[], Cause::Cleared);
        assert_eq!(tombs.len(), before, "same snapshot recorded once");
    }

    #[test]
    fn the_log_line_is_one_key_value_line() {
        let report = PrefixReport {
            prompt_tokens: 42_216,
            hit_tokens: 32_076,
            hit_kind: HitKind::Anchor,
            verdict: Verdict {
                reason: MissReason::Evicted,
                lost: 40_963,
                candidates: 2,
            },
            store_snapshots: 6,
            store_tokens: 114_000,
        };
        let line = report.log_line(17_156.4, 48.26, 1_566, "stop");
        assert_eq!(
            line,
            "tachyon: prefix prompt=42216 cached=32076 hit_kind=anchor candidates=2 \
             store=6/114000 miss=evicted lost=40963 prefill_ms=17156 decode_ms_tok=48.3 \
             out=1566 finish=stop"
        );
        assert!(!line.contains('\n'));
    }
}
