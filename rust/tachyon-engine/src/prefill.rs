//! One prompt's chunk grid.
//!
//! Nothing here touches MLX or a model: [`ChunkPlan`] is the arithmetic of how
//! a prefill cuts a prompt into chunks (segments between structural split
//! points, each chunked from its own start), which boundaries a cache state
//! may continue a prompt from bit for bit, and where a prefill keeps a prefix
//! snapshot. The prefill loop in `decode` is the only caller.

use std::ops::Range;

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
    /// whose split points below `p` were `below` in chunks of `chunk`,
    /// continues this plan with the chunks a cold run takes. `p` must leave
    /// the last token to the step, and the chunk extent must match: a row
    /// computed in a chunk of another size has other bits (MoE switches at
    /// 128 rows, QSA order follows the chunk end), so a state from a
    /// different chunk size never continues, even on a boundary of this
    /// plan's grid.
    pub fn continues(&self, p: usize, below: &[usize], chunk: usize) -> bool {
        p > 0
            && chunk == self.chunk
            && p <= self.head
            && self.is_boundary(p)
            && self.splits_below(p) == below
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
        assert!(plan.continues(13, &[5], 4));
        assert!(plan.continues(9, &[5], 4));
        assert!(plan.continues(29, &[5, 13], 4));
        assert!(plan.continues(30, &[5, 13, 29], 4), "the head itself");
        assert!(!plan.continues(31, &[5, 13, 29], 4), "past the head");
        assert!(!plan.continues(0, &[], 4));
        assert!(!plan.continues(10, &[5], 4), "off the segment grid");
        assert!(
            !plan.continues(13, &[], 4),
            "computed without the split at 5"
        );
        assert!(
            !plan.continues(13, &[5, 8], 4),
            "computed with another split"
        );
        assert!(plan.continues(4, &[], 4));
        // A state computed on the plain grid continues a prompt that splits
        // only past it.
        assert!(plan.continues(4, ChunkPlan::new(8, 4, &[]).splits_below(4), 4));
        // A state computed in another chunk size never continues, even where
        // its end is a boundary of this plan (1024 sits on a 512 grid), as
        // after a command-buffer timeout halves the chunk.
        assert!(!plan.continues(8, &[], 8), "another chunk extent");
        assert!(!plan.continues(13, &[5], 2), "another chunk extent");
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
