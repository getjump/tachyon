//! Pure prefill planner: chunked, ragged (varlen) prompt packing.
//!
//! Nothing here touches MLX or a model. [`plan`] turns prompt requests into
//! chunks of at most `budget` tokens; every chunk carries the flat slot layout
//! (`cu_seqlens`) and the causal mask descriptors a varlen SDPA kernel needs.
//!
//! # Chunk layout
//!
//! A chunk is a flat token buffer with one [`Span`] per sequence:
//!
//! ```text
//! slot:        0        488        512
//!              [ seq 0 ][ seq 1 ][ ... ]
//! cu_seqlens:  [0, 488, 512]
//! span:        { seq, token_start, len, kv_start }
//! ```
//!
//! `token_start` is the absolute position of the span's first token in its
//! prompt, not the slot. `cached` tokens before `token_start` are already in the
//! KV cache and are not part of the chunk.
//!
//! # Causal mask
//!
//! For a span with `q_len = len`, `kv_len = token_start + len - kv_start`, and
//! `slide = kv_len - q_len`, local query `j` sees the prefix
//!
//! ```text
//! keys kv_start .. kv_start + slide + j + 1
//! ```
//!
//! i.e. `kv_len` keys for the last query. The planner always uses
//! `kv_start == 0`, so `slide == token_start`; the field stays explicit so a
//! rolling cache window can raise `kv_start` without changing the descriptor.
//!
//! # Chunking and merging
//!
//! A long prompt is split at chunk boundaries, and the span in chunk `n+1`
//! attends the KV written by chunk `n`. One chunk therefore must never contain
//! two spans of the same sequence. [`PrefillPlan::try_merge`] refuses exactly
//! that incompatible merge, plus any merge over the token budget.
//! Cancellation removes spans and can make previously full chunks mergeable.
//!
//! # Determinism
//!
//! Requests are packed in input order and spans inside a chunk are sorted by
//! `(seq, token_start)`. Planning is greedy and leaves no holes, so the same
//! requests and budget always produce the same plan.

use std::fmt;
use std::ops::Range;

/// Stable request identifier chosen by the caller.
pub type SeqId = usize;

/// One prompt to prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillRequest {
    pub seq: SeqId,
    /// Total prompt length including the cached prefix.
    pub prompt_len: usize,
    /// Tokens already resident in the KV cache; `cached..prompt_len` is planned.
    pub cached: usize,
}

impl PrefillRequest {
    /// Request with no cached prefix.
    pub const fn new(seq: SeqId, prompt_len: usize) -> Self {
        Self {
            seq,
            prompt_len,
            cached: 0,
        }
    }

    /// Request whose first `cached` tokens are already in the KV cache.
    pub const fn with_cache(seq: SeqId, prompt_len: usize, cached: usize) -> Self {
        Self {
            seq,
            prompt_len,
            cached,
        }
    }

    /// Tokens this request still needs prefilled (`0` when fully cached).
    pub fn remaining(&self) -> usize {
        self.prompt_len.saturating_sub(self.cached)
    }
}

/// One sequence's slice inside a chunk, in absolute prompt positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub seq: SeqId,
    /// Absolute prompt position of the first token (>= `cached`).
    pub token_start: usize,
    /// Tokens in this chunk; always greater than zero.
    pub len: usize,
    /// Absolute first key position of the KV window (0 from the planner).
    pub kv_start: usize,
}

impl Span {
    /// Absolute exclusive end of this span's query/KV window.
    pub fn kv_end(&self) -> usize {
        self.token_start + self.len
    }

    /// Absolute position of local query token `local`.
    pub fn position(&self, local: usize) -> Option<usize> {
        (local < self.len).then(|| self.token_start + local)
    }
}

/// Causal mask tile for one span of a packed chunk.
///
/// Local query `j` sees `slide + j + 1` keys starting at `kv_start`; the last
/// query sees the full `kv_len` keys. The descriptor is rectangular and
/// monotone, which is how a varlen kernel builds block masks without
/// materialising an `O(q_len * kv_len)` matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalMask {
    /// Flat slot of the first query token.
    pub q_start: usize,
    /// Number of query tokens (== span length).
    pub q_len: usize,
    /// Absolute position of the first key in the KV window.
    pub kv_start: usize,
    /// Number of keys the last query may attend.
    pub kv_len: usize,
    /// Keys the first query may attend: `kv_len - q_len`.
    pub slide: usize,
}

impl CausalMask {
    /// Keys visible to local query `local`, counted from `kv_start`.
    ///
    /// `None` when `local >= q_len`.
    pub fn keys_visible(&self, local: usize) -> Option<usize> {
        (local < self.q_len).then(|| self.slide + local + 1)
    }

    /// Absolute key range visible to local query `local`.
    ///
    /// `None` when `local >= q_len`.
    pub fn visible_range(&self, local: usize) -> Option<Range<usize>> {
        let visible = self.keys_visible(local)?;
        Some(self.kv_start..self.kv_start + visible)
    }
}

/// One packed prefill step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    spans: Vec<Span>,
    cu_seqlens: Vec<usize>,
    masks: Vec<CausalMask>,
    tokens: usize,
}

impl Chunk {
    /// Spans in slot order, sorted by `(seq, token_start)`.
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// `len(spans) + 1` cumulative slot offsets, starting at 0.
    pub fn cu_seqlens(&self) -> &[usize] {
        &self.cu_seqlens
    }

    /// Mask descriptor per span, in the same order as [`Chunk::spans`].
    pub fn masks(&self) -> &[CausalMask] {
        &self.masks
    }

    /// Total tokens in the chunk (`<= plan.budget()`).
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Flat slot of span `index`.
    pub fn slot(&self, index: usize) -> Option<usize> {
        (index < self.spans.len()).then(|| self.cu_seqlens[index])
    }

    /// Whether the chunk holds work for `seq`.
    pub fn contains(&self, seq: SeqId) -> bool {
        self.spans.iter().any(|span| span.seq == seq)
    }
}

/// Chunks for every request that still needs prefill, plus bookkeeping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    budget: usize,
    chunks: Vec<Chunk>,
    skipped: Vec<SeqId>,
    cancelled: Vec<SeqId>,
}

impl PrefillPlan {
    /// Per-chunk token budget the plan was built with.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Packed chunks in execution order.
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Sum of chunk tokens; equals the remaining tokens of every live request.
    pub fn total_tokens(&self) -> usize {
        self.chunks.iter().map(Chunk::tokens).sum()
    }

    /// Requests that needed no prefill because their prefix was fully cached.
    pub fn skipped(&self) -> &[SeqId] {
        &self.skipped
    }

    /// Requests removed by [`PrefillPlan::cancel`], in cancellation order.
    pub fn cancelled(&self) -> &[SeqId] {
        &self.cancelled
    }

    pub fn is_cancelled(&self, seq: SeqId) -> bool {
        self.cancelled.contains(&seq)
    }

    /// Whether the plan still holds work for `seq`.
    pub fn covers(&self, seq: SeqId) -> bool {
        self.chunks.iter().any(|chunk| chunk.contains(seq))
    }

    /// First and exclusive last absolute token position planned for `seq`.
    pub fn seq_range(&self, seq: SeqId) -> Option<(usize, usize)> {
        let mut range: Option<(usize, usize)> = None;
        for span in self.chunks.iter().flat_map(|chunk| chunk.spans.iter()) {
            if span.seq != seq {
                continue;
            }
            let end = span.kv_end();
            range = Some(match range {
                Some((lo, hi)) => (lo.min(span.token_start), hi.max(end)),
                None => (span.token_start, end),
            });
        }
        range
    }

    /// Drop every span of `seq` and return the number of tokens removed.
    ///
    /// Cancellation never reorders or re-packs the surviving chunks; call
    /// [`PrefillPlan::merge_adjacent`] afterwards to reclaim room freed by the
    /// cancellation. Repeated cancellation is idempotent and returns 0.
    pub fn cancel(&mut self, seq: SeqId) -> usize {
        let budget = self.budget;
        let old = std::mem::take(&mut self.chunks);
        let mut kept = Vec::with_capacity(old.len());
        let mut removed = 0usize;
        for chunk in old {
            if !chunk.spans.iter().any(|span| span.seq == seq) {
                kept.push(chunk);
                continue;
            }
            let mut spans = chunk.spans;
            spans.retain(|span| span.seq != seq);
            removed += chunk.tokens - spans.iter().map(|span| span.len).sum::<usize>();
            if !spans.is_empty() {
                kept.push(build_chunk(spans, budget));
            }
        }
        self.chunks = kept;
        if removed > 0 && !self.cancelled.contains(&seq) {
            self.cancelled.push(seq);
        }
        removed
    }

    /// Merge chunks `index` and `index + 1` when they are compatible.
    ///
    /// Compatible means: no sequence occurs in both chunks (the second chunk
    /// would otherwise need KV the first chunk has not written yet) and the
    /// combined token count fits the budget. Returns whether a merge happened.
    pub fn try_merge(&mut self, index: usize) -> bool {
        if index + 1 >= self.chunks.len() {
            return false;
        }
        let (fits, disjoint) = {
            let a = &self.chunks[index];
            let b = &self.chunks[index + 1];
            let fits = a
                .tokens
                .checked_add(b.tokens)
                .is_some_and(|tokens| tokens <= self.budget);
            let disjoint = !a
                .spans
                .iter()
                .any(|sa| b.spans.iter().any(|sb| sa.seq == sb.seq));
            (fits, disjoint)
        };
        if !(fits && disjoint) {
            return false;
        }
        let next = self.chunks.remove(index + 1);
        let mut spans = std::mem::take(&mut self.chunks[index].spans);
        spans.extend(next.spans);
        self.chunks[index] = build_chunk(spans, self.budget);
        true
    }

    /// Greedily merge adjacent compatible chunks; returns the merge count.
    ///
    /// Every non-last chunk starts full, so without cancellation there is
    /// normally nothing to merge.
    pub fn merge_adjacent(&mut self) -> usize {
        let mut merged = 0usize;
        let mut index = 0usize;
        while index + 1 < self.chunks.len() {
            if self.try_merge(index) {
                merged += 1;
            } else {
                index += 1;
            }
        }
        merged
    }
}

/// Why a plan could not be built. No user-controlled input can panic the planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefillError {
    /// A chunk must hold at least one token.
    ZeroBudget,
    /// A request with no prompt tokens is meaningless.
    ZeroPrompt { seq: SeqId },
    /// More cached tokens than the prompt itself.
    CacheBeyondPrompt {
        seq: SeqId,
        cached: usize,
        prompt_len: usize,
    },
    /// The same request id appeared twice.
    DuplicateSeq { seq: SeqId },
    /// Checked arithmetic overflowed over token counts.
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for PrefillError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefillError::ZeroBudget => f.write_str("prefill token budget must be > 0"),
            PrefillError::ZeroPrompt { seq } => {
                write!(f, "sequence {seq} has zero prompt tokens")
            }
            PrefillError::CacheBeyondPrompt {
                seq,
                cached,
                prompt_len,
            } => write!(
                f,
                "sequence {seq} has {cached} cached tokens but prompt length {prompt_len}"
            ),
            PrefillError::DuplicateSeq { seq } => {
                write!(f, "sequence {seq} appears more than once")
            }
            PrefillError::ArithmeticOverflow(what) => {
                write!(f, "prefill arithmetic overflow: {what}")
            }
        }
    }
}

impl std::error::Error for PrefillError {}

pub type PrefillResult<T> = Result<T, PrefillError>;

/// Build the complete chunk plan for `requests`.
///
/// Requests are validated up front, packed greedily in input order, and split
/// only at the token budget. A request larger than the budget spans several
/// chunks; short requests share chunks with their neighbours.
pub fn plan(requests: &[PrefillRequest], budget: usize) -> PrefillResult<PrefillPlan> {
    if budget == 0 {
        return Err(PrefillError::ZeroBudget);
    }

    let mut seen: Vec<SeqId> = Vec::with_capacity(requests.len());
    let mut skipped: Vec<SeqId> = Vec::new();
    let mut total = 0usize;
    for request in requests {
        if request.prompt_len == 0 {
            return Err(PrefillError::ZeroPrompt { seq: request.seq });
        }
        if request.cached > request.prompt_len {
            return Err(PrefillError::CacheBeyondPrompt {
                seq: request.seq,
                cached: request.cached,
                prompt_len: request.prompt_len,
            });
        }
        if seen.contains(&request.seq) {
            return Err(PrefillError::DuplicateSeq { seq: request.seq });
        }
        seen.push(request.seq);
        total = total
            .checked_add(request.prompt_len - request.cached)
            .ok_or(PrefillError::ArithmeticOverflow("total prompt tokens"))?;
        if request.cached == request.prompt_len {
            skipped.push(request.seq);
        }
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    let mut spans: Vec<Span> = Vec::new();
    let mut used = 0usize;
    for request in requests {
        let mut position = request.cached;
        while position < request.prompt_len {
            let room = budget - used;
            let len = (request.prompt_len - position).min(room);
            spans.push(Span {
                seq: request.seq,
                token_start: position,
                len,
                kv_start: 0,
            });
            position += len;
            used += len;
            if used == budget {
                chunks.push(build_chunk(std::mem::take(&mut spans), budget));
                used = 0;
            }
        }
    }
    if !spans.is_empty() {
        chunks.push(build_chunk(spans, budget));
    }

    debug_assert_eq!(chunks.iter().map(Chunk::tokens).sum::<usize>(), total);
    Ok(PrefillPlan {
        budget,
        chunks,
        skipped,
        cancelled: Vec::new(),
    })
}

/// Canonicalise and derive slots/masks for one chunk.
///
/// Preconditions (guaranteed by [`plan`], [`PrefillPlan::cancel`], and
/// [`PrefillPlan::try_merge`]): every span is non-empty, `token_start + len`
/// does not overflow, and the summed length fits `budget`.
fn build_chunk(mut spans: Vec<Span>, budget: usize) -> Chunk {
    spans.sort_by_key(|span| (span.seq, span.token_start));

    let mut cu_seqlens = Vec::with_capacity(spans.len() + 1);
    let mut masks = Vec::with_capacity(spans.len());
    cu_seqlens.push(0);
    for span in &spans {
        let q_start = *cu_seqlens.last().unwrap();
        let tokens = q_start + span.len;
        cu_seqlens.push(tokens);
        let kv_len = span.kv_end() - span.kv_start;
        masks.push(CausalMask {
            q_start,
            q_len: span.len,
            kv_start: span.kv_start,
            kv_len,
            slide: kv_len - span.len,
        });
    }
    let tokens = *cu_seqlens.last().unwrap();
    debug_assert!(tokens <= budget);
    Chunk {
        spans,
        cu_seqlens,
        masks,
        tokens,
    }
}

// ---------------------------------------------------------------------------
// One prompt's chunks: segments between structural split points
// ---------------------------------------------------------------------------

/// How one prompt's prefill is cut into chunks.
///
/// The first `head` tokens are prefilled in chunks; the last prompt token runs
/// as a one-row step after them. Sorted split points cut `[0, head)` into
/// segments, and each segment is chunked by `chunk` from its own start, so the
/// last chunk of a segment is short. Without split points this is the plain
/// grid `[0, chunk), [chunk, 2 * chunk), ..`.
///
/// A row's bits depend on the extent of the chunk it was computed in (the MoE
/// kernel switches at 128 rows, the QSA top-k order follows the chunk end).
/// A cache state over the first `p` tokens therefore continues a prompt
/// bit-exactly only when both prompts cut `[0, p]` into the same chunks: `p`
/// is a boundary of the new plan and the split points below `p` are the same
/// ([`Self::continues`]). Nothing else about a plan reaches the rows below
/// `p`. Chat prompts put a split point where the next turn's prompt continues
/// (right after the generation header), so every turn resumes from an exact
/// state at the previous prompt's end, whatever the chunk size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkPlan {
    head: usize,
    chunk: usize,
    splits: Vec<usize>,
}

impl ChunkPlan {
    /// The plan for `head` chunked tokens. `splits` may be unsorted and
    /// repeat; points outside `(0, head]` are dropped. A zero `chunk` counts
    /// as one.
    pub fn new(head: usize, chunk: usize, splits: &[usize]) -> Self {
        let mut splits: Vec<usize> = splits
            .iter()
            .copied()
            .filter(|&s| s > 0 && s <= head)
            .collect();
        splits.sort_unstable();
        splits.dedup();
        Self {
            head,
            chunk: chunk.max(1),
            splits,
        }
    }

    /// Tokens prefilled in chunks.
    pub fn head(&self) -> usize {
        self.head
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// The split points, sorted, in `(0, head]`.
    pub fn splits(&self) -> &[usize] {
        &self.splits
    }

    /// The split points strictly below `p`: with the chunk size, all a plan's
    /// chunks below a boundary `p` depend on.
    pub fn splits_below(&self, p: usize) -> &[usize] {
        &self.splits[..self.splits.partition_point(|&s| s < p)]
    }

    /// The first split point (the end of a chat prompt's system prefix), 0
    /// without any.
    pub fn first_split(&self) -> usize {
        self.splits.first().copied().unwrap_or(0)
    }

    /// The last split point (a chat prompt's generation header), 0 without any.
    pub fn last_split(&self) -> usize {
        self.splits.last().copied().unwrap_or(0)
    }

    /// The last boundary on the last segment's own grid. Without split points
    /// it is the last multiple of `chunk` at or below `head`, where a later
    /// prompt that extends this one continues; with the split at `head` it is
    /// `head`.
    pub fn tail_grid(&self) -> usize {
        let s = self.last_split();
        s + (self.head - s) / self.chunk * self.chunk
    }

    /// Whether a chunk of this plan ends at `p` (0, the empty prefix, counts).
    pub fn is_boundary(&self, p: usize) -> bool {
        if p == 0 || p == self.head {
            return true;
        }
        if p > self.head {
            return false;
        }
        if self.splits.binary_search(&p).is_ok() {
            return true;
        }
        let start = self.splits_below(p).last().copied().unwrap_or(0);
        (p - start).is_multiple_of(self.chunk)
    }

    /// The chunk that starts at the boundary `at`; `None` from `head` on.
    pub fn next_chunk(&self, at: usize) -> Option<Range<usize>> {
        if at >= self.head {
            return None;
        }
        let next = self.splits.partition_point(|&s| s <= at);
        let segment_end = self.splits.get(next).copied().unwrap_or(self.head);
        Some(at..(at + self.chunk).min(segment_end))
    }

    /// The chunks from the boundary `from` to `head`.
    pub fn chunks_from(&self, from: usize) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut at = from;
        while let Some(c) = self.next_chunk(at) {
            at = c.end;
            out.push(c);
        }
        out
    }

    /// Every boundary in `(0, head]`, ascending.
    pub fn boundaries(&self) -> Vec<usize> {
        self.chunks_from(0).into_iter().map(|c| c.end).collect()
    }

    /// Whether a cache state over the first `p` tokens, computed by a prompt
    /// whose split points below `p` were `below`, continues this plan with
    /// the chunks a cold run takes. `p` must leave the last token to the step.
    pub fn continues(&self, p: usize, below: &[usize]) -> bool {
        p > 0 && p <= self.head && self.is_boundary(p) && self.splits_below(p) == below
    }

    /// Whether a prefill keeps a snapshot after `chunk`: at the first split
    /// (a system prefix other prompts share), the last split and the tail
    /// grid (where the next turn continues), and at the first boundary at or
    /// past each multiple of `every` (prompts sharing part of a session)
    /// unless the tail grid is closer than `every`. Other split points get
    /// none: each snapshot keeps its own copy of the attention buffers alive.
    pub fn snapshot_after(&self, chunk: &Range<usize>, every: usize) -> bool {
        let end = chunk.end;
        let tail = self.tail_grid();
        end == self.first_split()
            || end == self.last_split()
            || end == tail
            || (every > 0 && end / every > chunk.start / every && end + every <= tail)
    }

    /// The snapshot boundaries of a prefill from the boundary `from`.
    pub fn snapshot_points(&self, from: usize, every: usize) -> Vec<usize> {
        self.chunks_from(from)
            .into_iter()
            .filter(|c| self.snapshot_after(c, every))
            .map(|c| c.end)
            .collect()
    }
}

#[cfg(test)]
mod chunk_plan_tests {
    use super::ChunkPlan;

    #[test]
    fn without_split_points_the_plan_is_the_plain_grid() {
        let plan = ChunkPlan::new(10, 4, &[]);
        assert_eq!(plan.chunks_from(0), vec![0..4, 4..8, 8..10]);
        assert_eq!(plan.boundaries(), vec![4, 8, 10]);
        assert_eq!(plan.tail_grid(), 8);
        assert_eq!((plan.first_split(), plan.last_split()), (0, 0));
        for p in [0, 4, 8, 10] {
            assert!(plan.is_boundary(p), "{p}");
        }
        for p in [1, 3, 5, 9, 11] {
            assert!(!plan.is_boundary(p), "{p}");
        }
        assert_eq!(plan.chunks_from(8), vec![8..10]);
        assert!(plan.chunks_from(10).is_empty());
        assert!(ChunkPlan::new(0, 4, &[]).boundaries().is_empty());
    }

    #[test]
    fn each_segment_is_chunked_from_its_own_start() {
        // Splits 5 and 13 out of order, repeated, and one past the head.
        let plan = ChunkPlan::new(20, 4, &[13, 5, 5, 0, 21]);
        assert_eq!(plan.splits(), &[5, 13]);
        assert_eq!(
            plan.chunks_from(0),
            vec![0..4, 4..5, 5..9, 9..13, 13..17, 17..20]
        );
        assert_eq!(plan.tail_grid(), 17);
        assert_eq!(plan.splits_below(13), &[5]);
        assert_eq!(plan.splits_below(14), &[5, 13]);
        // From an inner boundary the chunks are the same as cold.
        assert_eq!(plan.chunks_from(9), vec![9..13, 13..17, 17..20]);
        // A split at the head: the last chunk ends there, the tail grid too.
        let plan = ChunkPlan::new(12, 4, &[3, 12]);
        assert_eq!(plan.chunks_from(0), vec![0..3, 3..7, 7..11, 11..12]);
        assert_eq!(plan.tail_grid(), 12);
    }

    #[test]
    fn chunk_size_variants_keep_segments_and_split_points() {
        let splits = [700, 2100, 2900];
        for chunk in [1, 7, 256, 512, 1024, 2048, 4096] {
            let plan = ChunkPlan::new(3000, chunk, &splits);
            let chunks = plan.chunks_from(0);
            assert_eq!(chunks.first().unwrap().start, 0);
            assert_eq!(chunks.last().unwrap().end, 3000);
            for w in chunks.windows(2) {
                assert_eq!(w[0].end, w[1].start, "contiguous at {chunk}");
            }
            for c in &chunks {
                assert!(c.len() <= chunk && !c.is_empty());
                assert!(plan.is_boundary(c.end));
                // No chunk straddles a split point.
                assert!(!splits.iter().any(|&s| c.start < s && s < c.end));
            }
            for s in splits {
                assert!(plan.boundaries().contains(&s), "split {s} at {chunk}");
            }
        }
    }

    #[test]
    fn a_state_continues_only_on_a_boundary_with_the_same_splits_below() {
        let plan = ChunkPlan::new(30, 4, &[5, 13, 29]);
        assert!(plan.continues(13, &[5]));
        assert!(plan.continues(9, &[5]));
        assert!(plan.continues(29, &[5, 13]));
        assert!(plan.continues(30, &[5, 13, 29]), "the head itself");
        assert!(!plan.continues(31, &[5, 13, 29]), "past the head");
        assert!(!plan.continues(0, &[]));
        assert!(!plan.continues(10, &[5]), "off the segment grid");
        assert!(!plan.continues(13, &[]), "computed without the split at 5");
        assert!(!plan.continues(13, &[5, 8]), "computed with another split");
        assert!(plan.continues(4, &[]));
        // A state computed on the plain grid continues a prompt that splits
        // only past it.
        assert!(plan.continues(4, ChunkPlan::new(8, 4, &[]).splits_below(4)));
    }

    #[test]
    fn snapshots_go_to_the_first_and_last_split_tail_and_every_crossing() {
        let plan = ChunkPlan::new(100, 8, &[10, 30, 50, 99]);
        // 30 and 50 are inner splits; 98 crosses 96 but the tail is at 99.
        assert_eq!(plan.snapshot_points(0, 32), vec![10, 38, 66, 99]);
        // A warm start past the first split takes only what lies ahead.
        assert_eq!(plan.snapshot_points(50, 32), vec![66, 99]);
        // Without split points: the grid crossings and the last grid point,
        // the snapshots of the old fixed grid.
        let grid = ChunkPlan::new(100, 8, &[]);
        assert_eq!(grid.snapshot_points(0, 32), vec![32, 64, 96]);
        // 64 is skipped: the tail grid point 88 follows within 32 tokens.
        assert_eq!(
            ChunkPlan::new(90, 8, &[]).snapshot_points(0, 32),
            vec![32, 88]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(seq: SeqId, prompt_len: usize) -> PrefillRequest {
        PrefillRequest::new(seq, prompt_len)
    }

    fn cached_request(seq: SeqId, prompt_len: usize, cached: usize) -> PrefillRequest {
        PrefillRequest::with_cache(seq, prompt_len, cached)
    }

    /// `(seq, token_start, len)` for every span of chunk `index`.
    fn span_triples(plan: &PrefillPlan, index: usize) -> Vec<(SeqId, usize, usize)> {
        plan.chunks()[index]
            .spans()
            .iter()
            .map(|span| (span.seq, span.token_start, span.len))
            .collect()
    }

    fn chunk_lengths(plan: &PrefillPlan) -> Vec<usize> {
        plan.chunks().iter().map(Chunk::tokens).collect()
    }

    fn spans_of(plan: &PrefillPlan, seq: SeqId) -> Vec<(usize, usize, Span)> {
        let mut out = Vec::new();
        for (chunk_index, chunk) in plan.chunks().iter().enumerate() {
            for (span_index, span) in chunk.spans().iter().enumerate() {
                if span.seq == seq {
                    out.push((chunk_index, span_index, *span));
                }
            }
        }
        out
    }

    /// Structural invariant checker shared by the property tests.
    fn check_plan(plan: &PrefillPlan, requests: &[PrefillRequest]) {
        let mut expected = 0usize;
        for request in requests {
            let spans = spans_of(plan, request.seq);
            if plan.is_cancelled(request.seq) || request.cached == request.prompt_len {
                assert!(spans.is_empty(), "seq {} has unexpected work", request.seq);
                continue;
            }
            let mut position = request.cached;
            let mut previous: Option<(usize, usize, usize)> = None;
            for (chunk_index, span_index, span) in &spans {
                assert!(span.len > 0);
                assert_eq!(span.token_start, position, "seq {}", request.seq);
                assert_eq!(span.kv_start, 0);
                if let Some((last_chunk, last_kv_len, last_slide)) = previous {
                    assert!(*chunk_index > last_chunk, "seq {} chunk order", request.seq);
                    let mask = plan.chunks()[*chunk_index].masks()[*span_index];
                    assert!(mask.kv_len > last_kv_len);
                    assert!(mask.slide > last_slide);
                }
                let chunk = &plan.chunks()[*chunk_index];
                let mask = chunk.masks()[*span_index];
                assert_eq!(mask.q_start, chunk.cu_seqlens()[*span_index]);
                assert_eq!(mask.q_len, span.len);
                assert_eq!(mask.kv_start, span.kv_start);
                assert_eq!(mask.kv_len, span.kv_end() - span.kv_start);
                assert_eq!(mask.slide, span.token_start - span.kv_start);
                assert_eq!(mask.slide + mask.q_len, mask.kv_len);
                for local in 0..span.len {
                    assert_eq!(mask.keys_visible(local), Some(span.token_start + local + 1));
                    assert_eq!(
                        mask.visible_range(local),
                        Some(span.kv_start..span.token_start + local + 1)
                    );
                }
                assert_eq!(mask.keys_visible(span.len), None);
                assert_eq!(mask.visible_range(span.len), None);
                previous = Some((*chunk_index, mask.kv_len, mask.slide));
                position += span.len;
            }
            assert_eq!(position, request.prompt_len, "seq {}", request.seq);
            expected += request.prompt_len - request.cached;
        }
        assert_eq!(plan.total_tokens(), expected);

        let budget = plan.budget();
        for chunk in plan.chunks() {
            assert!(!chunk.spans().is_empty());
            assert!(chunk.tokens() <= budget);
            assert_eq!(chunk.cu_seqlens().len(), chunk.spans().len() + 1);
            assert_eq!(chunk.cu_seqlens()[0], 0);
            let mut used = 0usize;
            for (span_index, span) in chunk.spans().iter().enumerate() {
                assert_eq!(chunk.cu_seqlens()[span_index], used);
                used += span.len;
                assert_eq!(chunk.cu_seqlens()[span_index + 1], used);
                assert_eq!(chunk.slot(span_index), Some(chunk.cu_seqlens()[span_index]));
                for other in &chunk.spans()[span_index + 1..] {
                    assert_ne!(span.seq, other.seq, "duplicate seq in one chunk");
                }
            }
            assert_eq!(used, chunk.tokens());
        }
    }

    #[test]
    fn two_thousand_token_prompt_is_chunked() {
        let plan = plan(&[request(0, 2000)], 512).unwrap();

        assert_eq!(plan.chunk_count(), 4);
        assert_eq!(chunk_lengths(&plan), [512, 512, 512, 464]);
        assert_eq!(plan.total_tokens(), 2000);
        assert!(plan.cancelled().is_empty());

        let starts: Vec<usize> = plan
            .chunks()
            .iter()
            .map(|chunk| chunk.spans()[0].token_start)
            .collect();
        assert_eq!(starts, [0, 512, 1024, 1536]);

        let ends: Vec<usize> = plan
            .chunks()
            .iter()
            .map(|chunk| chunk.spans()[0].kv_end())
            .collect();
        assert_eq!(ends, [512, 1024, 1536, 2000]);

        for (index, chunk) in plan.chunks().iter().enumerate() {
            assert!(chunk.tokens() <= 512);
            assert_eq!(chunk.cu_seqlens(), &[0, chunk.tokens()]);
            let span = chunk.spans()[0];
            let mask = chunk.masks()[0];
            assert_eq!(mask.q_len, chunk.tokens());
            assert_eq!(mask.q_start, 0);
            assert_eq!(mask.kv_start, 0);
            assert_eq!(mask.kv_len, span.kv_end());
            assert_eq!(mask.slide, span.token_start);
            assert_eq!(mask.slide, index * 512);
            assert_eq!(mask.keys_visible(0), Some(span.token_start + 1));
            assert_eq!(mask.keys_visible(chunk.tokens() - 1), Some(span.kv_end()));
        }
        assert_eq!(plan.seq_range(0), Some((0, 2000)));
        check_plan(&plan, &[request(0, 2000)]);
    }

    #[test]
    fn ragged_three_sequences_pack_without_padding() {
        let requests = [request(0, 1000), request(1, 37), request(2, 300)];
        let plan = plan(&requests, 512).unwrap();

        // ceil(1337 / 512) == 3 chunks, versus 3000 tokens for a padded batch.
        assert_eq!(plan.chunk_count(), 3);
        assert_eq!(plan.total_tokens(), 1337);
        assert_eq!(span_triples(&plan, 0), vec![(0, 0, 512)]);
        assert_eq!(span_triples(&plan, 1), vec![(0, 512, 488), (1, 0, 24)]);
        assert_eq!(span_triples(&plan, 2), vec![(1, 24, 13), (2, 0, 300)]);
        assert_eq!(chunk_lengths(&plan), [512, 512, 313]);

        assert_eq!(plan.chunks()[1].cu_seqlens(), &[0, 488, 512]);
        assert_eq!(plan.chunks()[2].cu_seqlens(), &[0, 13, 313]);
        assert_eq!(plan.seq_range(0), Some((0, 1000)));
        assert_eq!(plan.seq_range(1), Some((0, 37)));
        assert_eq!(plan.seq_range(2), Some((0, 300)));
        check_plan(&plan, &requests);
    }

    #[test]
    fn zero_length_requests_are_rejected() {
        assert_eq!(
            plan(&[request(3, 0)], 512),
            Err(PrefillError::ZeroPrompt { seq: 3 })
        );
        assert_eq!(
            plan(&[cached_request(4, 10, 11)], 512),
            Err(PrefillError::CacheBeyondPrompt {
                seq: 4,
                cached: 11,
                prompt_len: 10,
            })
        );
        assert_eq!(
            plan(&[request(5, 4), request(5, 4)], 512),
            Err(PrefillError::DuplicateSeq { seq: 5 })
        );
    }

    #[test]
    fn zero_budget_is_rejected() {
        assert_eq!(plan(&[request(0, 1)], 0), Err(PrefillError::ZeroBudget));
    }

    #[test]
    fn budget_overflow_is_split_never_exceeded() {
        let plan = plan(&[request(0, 1000)], 128).unwrap();

        assert_eq!(plan.chunk_count(), 8);
        assert_eq!(
            chunk_lengths(&plan),
            [128, 128, 128, 128, 128, 128, 128, 104]
        );
        assert!(plan.chunks().iter().all(|chunk| chunk.tokens() <= 128));
        assert_eq!(plan.total_tokens(), 1000);
        assert_eq!(plan.seq_range(0), Some((0, 1000)));
        check_plan(&plan, &[request(0, 1000)]);
    }

    #[test]
    fn chunk_boundaries_and_cached_prefix() {
        // An exact multiple of the budget has no trailing partial chunk.
        let exact = plan(&[request(0, 1024)], 512).unwrap();
        assert_eq!(chunk_lengths(&exact), [512, 512]);
        assert_eq!(exact.chunks()[1].spans()[0].token_start, 512);

        // With half the prompt cached, only the suffix is planned and every
        // span attends the whole 0..token_start+len KV window.
        let cached = plan(&[cached_request(9, 1024, 512)], 512).unwrap();
        assert_eq!(cached.chunk_count(), 1);
        assert_eq!(span_triples(&cached, 0), vec![(9, 512, 512)]);
        let mask = cached.chunks()[0].masks()[0];
        assert_eq!(mask.kv_len, 1024);
        assert_eq!(mask.slide, 512);
        assert_eq!(mask.keys_visible(0), Some(513));
        assert_eq!(cached.seq_range(9), Some((512, 1024)));

        // A fully cached request is skipped, not rejected.
        let done = plan(&[cached_request(7, 100, 100)], 512).unwrap();
        assert_eq!(done.chunk_count(), 0);
        assert_eq!(done.total_tokens(), 0);
        assert_eq!(done.skipped(), &[7]);
        assert!(done.chunks().is_empty());
    }

    #[test]
    fn deterministic_packing() {
        let requests = [request(0, 1300), request(1, 77), request(2, 512)];
        let first = plan(&requests, 256).unwrap();
        let second = plan(&requests, 256).unwrap();
        let third = plan(&requests, 256).unwrap();

        assert_eq!(first, second);
        assert_eq!(second, third);
        assert_eq!(first.total_tokens(), 1889);
        assert_eq!(first.chunk_count(), first.total_tokens().div_ceil(256));
        check_plan(&first, &requests);
    }

    #[test]
    fn empty_plan_is_valid() {
        let plan = plan(&[], 512).unwrap();
        assert_eq!(plan.chunk_count(), 0);
        assert_eq!(plan.total_tokens(), 0);
        assert!(plan.skipped().is_empty());
        assert!(plan.cancelled().is_empty());
    }

    #[test]
    fn cancellation_then_merge_reclaims_room() {
        // Chunk 0 is exactly full with seq 0 (300) + seq 1 (100); chunk 1 has
        // seq 2 (100). Cancelling seq 1 leaves 300 + 100 <= 400: mergeable.
        let requests = [request(0, 300), request(1, 100), request(2, 100)];
        let mut plan = plan(&requests, 400).unwrap();
        assert_eq!(plan.chunk_count(), 2);
        assert_eq!(chunk_lengths(&plan), [400, 100]);

        assert_eq!(plan.cancel(1), 100);
        assert_eq!(plan.chunk_count(), 2);
        assert_eq!(plan.total_tokens(), 400);
        assert_eq!(plan.cancelled(), &[1]);
        assert!(plan.is_cancelled(1));
        assert!(!plan.covers(1));
        assert_eq!(plan.cancel(1), 0);
        assert_eq!(plan.cancelled(), &[1]);

        assert_eq!(plan.merge_adjacent(), 1);
        assert_eq!(plan.chunk_count(), 1);
        assert_eq!(plan.total_tokens(), 400);
        assert_eq!(span_triples(&plan, 0), vec![(0, 0, 300), (2, 0, 100)]);
        check_plan(&plan, &requests);
    }

    #[test]
    fn incompatible_merges_are_refused() {
        // Chunk 1 continues seq 1 from chunk 0; merging would need seq 1's KV
        // before chunk 0 has written it.
        let requests = [request(0, 300), request(1, 200)];
        let mut plan = plan(&requests, 400).unwrap();
        assert_eq!(plan.chunk_count(), 2);
        assert_eq!(chunk_lengths(&plan), [400, 100]);
        assert!(!plan.try_merge(0));
        assert_eq!(plan.chunk_count(), 2);
        assert_eq!(plan.merge_adjacent(), 0);
        check_plan(&plan, &requests);

        assert!(!plan.try_merge(5));
    }

    #[test]
    fn cancellation_of_unknown_sequence_is_a_noop() {
        let mut plan = plan(&[request(0, 10)], 8).unwrap();
        assert_eq!(plan.cancel(99), 0);
        assert!(!plan.is_cancelled(99));
        assert_eq!(plan.total_tokens(), 10);
        assert!(plan.chunks().iter().all(|chunk| chunk.tokens() <= 8));
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }
    }

    fn random_requests(rng: &mut Rng) -> Vec<PrefillRequest> {
        let count = 1 + rng.below(6);
        (0..count)
            .map(|seq| {
                let prompt_len = 1 + rng.below(1500);
                let cached = rng.below(prompt_len + 1);
                PrefillRequest::with_cache(seq, prompt_len, cached)
            })
            .collect()
    }

    #[test]
    fn property_conservation_of_token_count() {
        let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
        for _ in 0..48 {
            let requests = random_requests(&mut rng);
            let budget = 1 + rng.below(512);
            let plan = plan(&requests, budget).unwrap();

            check_plan(&plan, &requests);
            let remaining: usize = requests.iter().map(PrefillRequest::remaining).sum();
            assert_eq!(plan.total_tokens(), remaining);
            assert_eq!(plan.budget(), budget);
            assert_eq!(
                plan.chunk_count(),
                remaining.div_ceil(budget).max(usize::from(remaining > 0))
            );

            for request in &requests {
                if request.cached == request.prompt_len {
                    assert!(plan.skipped().contains(&request.seq));
                } else {
                    assert_eq!(
                        plan.seq_range(request.seq),
                        Some((request.cached, request.prompt_len))
                    );
                }
            }
        }
    }

    #[test]
    fn property_no_request_split_across_incompatible_chunks() {
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_F00D);
        for _ in 0..48 {
            let requests = random_requests(&mut rng);
            let budget = 1 + rng.below(512);
            let mut plan = plan(&requests, budget).unwrap();
            check_plan(&plan, &requests);

            let mut index = 0usize;
            while index + 1 < plan.chunk_count() {
                let disjoint = {
                    let a = &plan.chunks()[index];
                    let b = &plan.chunks()[index + 1];
                    !a.spans()
                        .iter()
                        .any(|sa| b.spans().iter().any(|sb| sa.seq == sb.seq))
                };
                let fits = {
                    let a = &plan.chunks()[index];
                    let b = &plan.chunks()[index + 1];
                    a.tokens()
                        .checked_add(b.tokens())
                        .is_some_and(|tokens| tokens <= budget)
                };
                let merged = plan.try_merge(index);
                assert_eq!(merged, disjoint && fits);
                if merged {
                    check_plan(&plan, &requests);
                } else {
                    index += 1;
                }
            }
        }
    }

    #[test]
    fn property_mask_monotonicity() {
        let mut rng = Rng::new(0x0123_4567_89AB_CDEF);
        for _ in 0..48 {
            let requests = random_requests(&mut rng);
            let budget = 1 + rng.below(512);
            let plan = plan(&requests, budget).unwrap();

            for request in &requests {
                let spans = spans_of(&plan, request.seq);
                if spans.is_empty() {
                    continue;
                }
                let mut previous_mask: Option<CausalMask> = None;
                for (chunk_index, span_index, span) in spans {
                    let mask = plan.chunks()[chunk_index].masks()[span_index];
                    // Prefixes only grow: each chunk's KV window contains the
                    // previous one plus this span's tokens.
                    if let Some(previous) = previous_mask {
                        assert!(mask.kv_len > previous.kv_len);
                        assert!(mask.slide > previous.slide);
                        assert_eq!(mask.kv_start, previous.kv_start);
                    }
                    // Within a span, visibility rises by exactly one per query.
                    for local in 0..mask.q_len {
                        assert_eq!(mask.keys_visible(local), Some(mask.slide + local + 1));
                        assert_eq!(
                            mask.visible_range(local).unwrap().end,
                            span.token_start + local + 1
                        );
                    }
                    // Last query sees the whole window; next query sees nothing.
                    assert_eq!(mask.keys_visible(mask.q_len - 1), Some(mask.kv_len));
                    assert_eq!(mask.keys_visible(mask.q_len), None);
                    previous_mask = Some(mask);
                }
            }
        }
    }

    #[test]
    fn property_cancellation_preserves_conservation() {
        let mut rng = Rng::new(0xC0FF_EE00_1234_5678);
        for _ in 0..32 {
            let requests = random_requests(&mut rng);
            let budget = 1 + rng.below(512);
            let mut plan = plan(&requests, budget).unwrap();
            let before = plan.total_tokens();
            let victim = requests[rng.below(requests.len())].seq;
            let removed = plan.cancel(victim);

            assert_eq!(plan.total_tokens(), before - removed);
            if requests[victim].cached == requests[victim].prompt_len {
                assert_eq!(removed, 0);
                assert!(!plan.is_cancelled(victim));
            } else {
                assert!(removed > 0);
                assert!(plan.is_cancelled(victim));
                assert!(!plan.covers(victim));
            }
            assert_eq!(plan.cancel(victim), 0);
            check_plan(&plan, &requests);

            plan.merge_adjacent();
            check_plan(&plan, &requests);
            assert_eq!(plan.total_tokens(), before - removed);
        }
    }
}
